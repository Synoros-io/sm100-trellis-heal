// SPDX-License-Identifier: FSL-1.1-ALv2
// Zero-PyTorch CLI Driver for the 2x NVIDIA B200 SM100a Box-12 Trellis QAH Engine (`sm100_train`).
// Supports:
//   --mode evaluate    Step-0 & Reload exact BF16 parity gate + optional 152/152 SHA-256 export verification
//   --mode train-p1    Phase 1 (16K, staged curriculum + CDMA moderate LR decay, codes + scales + tables + resnap)
//   --mode train-long  Phase 2A/2B/2 (256K/512K/1M, 6-visit block AC, frozen codes, interleaved short replay)
//   --mode train-p3    Phase 3 (16K, frozen codes + CDMA moderate LR + Continuous EMA + raw-vs-EMA winner export)

#include "engine.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace sm100;

std::string basename_of(const std::string &path) {
  auto p = path.find_last_of('/');
  return (p == std::string::npos) ? path : path.substr(p + 1);
}

// Drop set keyed by (pack_basename, win_len, win_idx) — loaded from a plain whitespace TSV/list
// (`pack_name win_len win_idx [# comment]`) produced by offline token hygiene auditing.
// Lets us filter defective windows in memory with zero mutation of SHA-256-verified .pack files.
using DropKey = std::tuple<std::string, int, int>;

std::set<DropKey> load_drop_windows(const std::string &path) {
  std::set<DropKey> out;
  if (path.empty()) return out;
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("cannot open --drop-windows file: " + path);
  std::string line;
  while (std::getline(ifs, line)) {
    auto hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    std::istringstream iss(line);
    std::string pack_name;
    int win_len = 0, win_idx = -1;
    if (!(iss >> pack_name >> win_len >> win_idx)) continue;
    out.emplace(basename_of(pack_name), win_len, win_idx);
  }
  std::printf("[DropMask] loaded %zu dropped window entries from %s\n", out.size(), path.c_str());
  return out;
}

// Persistent per-pack shuffled window stream: keeps a continuous cursor across curriculum stages
// so moving 1A -> 1B -> 1C never resets a pack back to window 0 or over-repeats early windows.
struct PackStream {
  std::string path;
  std::string base_name;
  BinaryPack pack;
  std::vector<int> valid_windows;
  std::vector<int> perm;
  int seq_len = P1_SEQ_LEN;
  int seed = 1234;
  int epoch = -1;
  size_t cursor = 0;

  void open(const std::string &p, int target_seq_len, int rng_seed, bool fix_role_parity,
            const std::set<DropKey> &drop_set) {
    path = p;
    base_name = basename_of(p);
    seq_len = target_seq_len;
    seed = rng_seed;
    bool is_charter = (p.find("identity_charter") != std::string::npos);
    pack.open(p, is_charter, fix_role_parity);
    int n_win = pack.num_windows(seq_len);
    valid_windows.reserve(n_win);
    int dropped = 0;
    for (int wi = 0; wi < n_win; ++wi) {
      if (drop_set.count(DropKey{base_name, seq_len, wi})) {
        dropped++;
        continue;
      }
      valid_windows.push_back(wi);
    }
    if (valid_windows.empty()) {
      throw std::runtime_error("PackStream: zero remaining valid windows in " + p);
    }
    if (dropped > 0) {
      std::printf("[PackStream] %s (seq=%d): kept %zu / %d windows (dropped %d via drop-mask)\n",
                  base_name.c_str(), seq_len, valid_windows.size(), n_win, dropped);
    }
  }

  void skip() { cursor++; }

  WindowView next() {
    const size_t n = valid_windows.size();
    int ep = static_cast<int>(cursor / n);
    if (ep != epoch) {
      epoch = ep;
      perm.resize(n);
      std::iota(perm.begin(), perm.end(), 0);
      std::mt19937_64 rng(uint64_t(seed) + 1000003ULL * uint64_t(epoch));
      std::shuffle(perm.begin(), perm.end(), rng);
    }
    int wi = valid_windows[perm[cursor % n]];
    cursor++;
    return pack.window(wi, seq_len);
  }
};

// Multi-stage progressive curriculum sampler:
//   - Accepts `stage1|stage2|stage3` where each stage is a comma-separated list of
//     `pack_dir[:weight[:fixrole]]` entries.
//   - Within a stage, draws packs probabilistically proportional to `(valid_windows * weight)`
//     using a deterministic per-stage RNG, while advancing each pack's persistent PackStream cursor.
//   - Single-stage `--train-packs` is simply a 1-stage curriculum.
struct CurriculumSampler {
  struct StageEntry {
    int pack_idx = 0;
    double weight = 1.0;
    double cum_prob = 0.0;
  };
  struct Stage {
    int end_step = 0; // exclusive upper bound (last stage extends to infinity)
    std::vector<StageEntry> entries;
  };

  std::vector<std::unique_ptr<PackStream>> streams;
  std::map<std::string, int> path_to_idx;
  std::vector<Stage> stages;
  std::mt19937_64 stage_rng;
  int seq_len = P1_SEQ_LEN;

  void open(const std::string &stage_spec_pipe,
            const std::string &stage_ends_csv,
            int target_seq_len,
            int rng_seed,
            const std::set<DropKey> &drop_set,
            bool global_fix_role) {
    seq_len = target_seq_len;
    stage_rng.seed(uint64_t(rng_seed) ^ 0x9E3779B97F4A7C15ULL);

    // Parse stage end steps (optional; default single stage or equal split)
    std::vector<int> ends;
    if (!stage_ends_csv.empty()) {
      std::stringstream es(stage_ends_csv);
      std::string tok;
      while (std::getline(es, tok, ',')) {
        if (!tok.empty()) ends.push_back(std::stoi(tok));
      }
    }

    // Split curriculum stages on '|'
    std::stringstream ss(stage_spec_pipe);
    std::string stage_str;
    int s_idx = 0;
    while (std::getline(ss, stage_str, '|')) {
      if (stage_str.empty()) continue;
      Stage st;
      st.end_step = (s_idx < static_cast<int>(ends.size())) ? ends[s_idx] : INT32_MAX;

      std::stringstream ps(stage_str);
      std::string item;
      double total_mass = 0.0;
      while (std::getline(ps, item, ',')) {
        if (item.empty()) continue;
        // Parse `path[:weight[:fixrole]]`
        bool fix_role = global_fix_role;
        double weight = 1.0;
        std::string path = item;

        auto last_colon = path.rfind(':');
        if (last_colon != std::string::npos) {
          std::string tail = path.substr(last_colon + 1);
          if (tail == "fixrole") {
            fix_role = true;
            path = path.substr(0, last_colon);
            last_colon = path.rfind(':');
          }
          if (last_colon != std::string::npos) {
            std::string w_str = path.substr(last_colon + 1);
            char *endp = nullptr;
            double w = std::strtod(w_str.c_str(), &endp);
            if (endp && *endp == '\0' && w >= 0.0 && std::isfinite(w)) {
              path = path.substr(0, last_colon);
              weight = w;
            }
          }
        }
        if (weight <= 0.0) continue;

        int pid = -1;
        auto it = path_to_idx.find(path);
        if (it != path_to_idx.end()) {
          pid = it->second;
          if (streams[pid]->pack.fix_role_parity != fix_role) {
            throw std::runtime_error("CurriculumSampler: conflicting fixrole policy on reused pack " + path);
          }
        } else {
          pid = static_cast<int>(streams.size());
          auto ps_obj = std::make_unique<PackStream>();
          ps_obj->open(path, seq_len, rng_seed + 997 * pid, fix_role, drop_set);
          streams.push_back(std::move(ps_obj));
          path_to_idx[path] = pid;
        }

        double mass = double(streams[pid]->valid_windows.size()) * weight;
        total_mass += mass;
        st.entries.push_back(StageEntry{pid, mass, 0.0});
      }
      if (st.entries.empty() || total_mass <= 0.0) {
        throw std::runtime_error("CurriculumSampler: empty stage " + std::to_string(s_idx));
      }
      double acc = 0.0;
      for (auto &e : st.entries) {
        acc += e.weight / total_mass;
        e.cum_prob = acc;
      }
      st.entries.back().cum_prob = 1.0;
      std::printf("[Curriculum stage %d] end_step=%d packs=%zu weighted_windows=%.0f (seq=%d)\n",
                  s_idx, st.end_step, st.entries.size(), total_mass, seq_len);
      stages.push_back(std::move(st));
      s_idx++;
    }
    if (stages.empty()) throw std::runtime_error("CurriculumSampler: zero stages loaded");
    if (stages.size() == 1 && !ends.empty()) {
      throw std::runtime_error("CurriculumSampler: --stage-ends must be empty for a single stage");
    }
    if (stages.size() > 1) {
      if (ends.size() != stages.size() - 1) {
        throw std::runtime_error("CurriculumSampler: --stage-ends must have exactly stages-1 (" +
                                 std::to_string(stages.size() - 1) + ") strictly increasing boundaries");
      }
      for (size_t i = 0; i < ends.size(); ++i) {
        if (ends[i] <= 0 || (i > 0 && ends[i] <= ends[i - 1])) {
          throw std::runtime_error("CurriculumSampler: --stage-ends must be positive and strictly increasing");
        }
      }
    }
  }

  int pick_pack_idx(int step_idx) {
    size_t si = 0;
    while (si + 1 < stages.size() && step_idx >= stages[si].end_step) si++;
    const Stage &st = stages[si];
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double u = uni(stage_rng);
    for (const auto &e : st.entries) {
      if (u <= e.cum_prob) return e.pack_idx;
    }
    return st.entries.back().pack_idx;
  }

  void skip_window(int step_idx) { streams[pick_pack_idx(step_idx)]->skip(); }

  WindowView next_window(int step_idx) { return streams[pick_pack_idx(step_idx)]->next(); }
};

void verify_step0_export_identity(const std::string &fit_dir, const std::string &export_dir) {
  std::ifstream ifs(fit_dir + "/SHA256SUMS");
  if (!ifs) throw std::runtime_error("missing " + fit_dir + "/SHA256SUMS");
  std::string line;
  int checked = 0, mismatched = 0;
  while (std::getline(ifs, line)) {
    if (line.size() < 67) continue;
    std::string want_sha = line.substr(0, 64);
    std::string fname = line.substr(66);
    if (fname.rfind("layer", 0) != 0 && fname.rfind("trellis-table-", 0) != 0) continue;
    std::string got_sha = st::Sha256::file_hex(export_dir + "/" + fname);
    checked++;
    if (got_sha != want_sha) {
      std::fprintf(stderr, "STEP-0 EXPORT SHA MISMATCH: %s got=%s want=%s\n",
                   fname.c_str(), got_sha.c_str(), want_sha.c_str());
      mismatched++;
    }
  }
  if (mismatched > 0 || checked < 156) {
    throw std::runtime_error("Step-0 export parity FAILED: checked=" + std::to_string(checked)
                             + " mismatched=" + std::to_string(mismatched));
  }
  std::printf("[Step-0 Export Parity] PASS: %d/%d Box-12 expert + table safetensors SHA-256 BIT-IDENTICAL!\n",
              checked, checked);
}

void print_usage(const char *prog) {
  std::fprintf(stderr,
      "Usage: %s --mode <evaluate|train-p1|train-long|train-p3>\n"
      "  --model-dir <Inkling-2-Mini dir>    --fit-dir <export_v945_refit_v2 dir>\n"
      "  --t3-basis-st <basis.safetensors>   [--t3-basis-pt <basis.pt>]\n"
      "  [--dense-file <dense.safetensors>]  [--fit-tag <tag>]\n"
      "  [--train-packs <spec1,spec2,...>]   [--curriculum-stages <s1|s2|s3>] [--stage-ends <e1,e2>]\n"
      "  [--drop-windows <tsv_path>]         [--fix-chat-role-parity]\n"
      "  [--replay-packs <spec>]             [--replay-seq-len <int>] [--replay-every <int>] [--replay-grad-accum <int>]\n"
      "  [--eval-pack <pack_dir>]            [--eval-replies <pack_dir>] [--eval-seq-len <int>] [--eval-max-windows <int>]\n"
      "  [--output-dir <dir>]                [--verify-step0-export <dir>]\n"
      "  [--seq-len <int>] [--grad-accum <int>] [--teacher-pack-mbs <int>] [--ac-stride <int>]\n"
      "  [--start-step <int>] [--max-steps <int>] [--warmup-steps <int>] [--min-lr-ratio <f>] [--eval-every <int>] [--save-every <int>]\n"
      "  [--resnap-every <int>] [--no-train-codes] [--no-eval-bf16-moe] [--export-f32-controllers] [--skip-input-sha-check]\n"
      "  [--reload-target-kl <f>] [--reload-max-delta <f>] [--kv-k-bits <int>] [--kv-v-bits <int>]\n" 
      "  [--lr-2b <f>] [--lr-scale <f>] [--lr-table <f>] [--lr-controllers <f>]\n"
      "  [--lr-sconv <f>] [--lr-queries <f>] [--hidden-align-weight <f>] [--reverse-kl-weight <f>]\n",
      prog);
}

} // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  std::setvbuf(stderr, nullptr, _IOLBF, 0);
  TrainConfig cfg;
  int eval_seq_len = 16384;
  int eval_max_windows = 0;
  double reload_target_kl = -1.0;
  double reload_max_delta = 1.0e-4;
  std::string verify_export_dir;
  std::string curriculum_stages;
  std::string stage_ends_csv;
  std::string drop_windows_path;
  std::string replay_packs_spec;
  int replay_seq_len = P1_SEQ_LEN;
  int replay_every = 3; // ~33% short replay during Phase 2 (ProLong 60:40 inspired)
  int replay_grad_accum = P1_LOCAL_GA;

  for (int i = 1; i < argc; ++i) {
    auto next = [&](const char *flag) -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", flag); std::exit(2); }
      return argv[++i];
    };
    std::string arg = argv[i];
    if (arg == "--mode") {
      std::string m = next("--mode");
      if (m == "evaluate") cfg.mode = RunMode::Evaluate;
      else if (m == "train-p1") cfg.mode = RunMode::TrainPhase1;
      else if (m == "train-long") cfg.mode = RunMode::TrainLong;
      else if (m == "train-p3") cfg.mode = RunMode::TrainPhase3;
      else { std::fprintf(stderr, "unknown mode: %s\n", m.c_str()); return 2; }
    }
    else if (arg == "--model-dir") cfg.model_dir = next(arg.c_str());
    else if (arg == "--fit-dir") cfg.fit_dir = next(arg.c_str());
    else if (arg == "--dense-file") cfg.dense_file = next(arg.c_str());
    else if (arg == "--fit-tag") cfg.fit_tag = next(arg.c_str());
    else if (arg == "--t3-basis-st") cfg.t3_basis_st = next(arg.c_str());
    else if (arg == "--t3-basis-pt") cfg.t3_basis_pt = next(arg.c_str());
    else if (arg == "--tq-signs-file") cfg.tq_signs_file = next(arg.c_str());
    else if (arg == "--train-packs") cfg.train_pack_list = next(arg.c_str());
    else if (arg == "--curriculum-stages") curriculum_stages = next(arg.c_str());
    else if (arg == "--stage-ends") stage_ends_csv = next(arg.c_str());
    else if (arg == "--drop-windows") drop_windows_path = next(arg.c_str());
    else if (arg == "--fix-chat-role-parity") cfg.fix_chat_role_parity = true;
    else if (arg == "--replay-packs") replay_packs_spec = next(arg.c_str());
    else if (arg == "--replay-seq-len") replay_seq_len = std::stoi(next(arg.c_str()));
    else if (arg == "--replay-every") replay_every = std::stoi(next(arg.c_str()));
    else if (arg == "--replay-grad-accum") replay_grad_accum = std::stoi(next(arg.c_str()));
    else if (arg == "--eval-pack") cfg.eval_pack_dir = next(arg.c_str());
    else if (arg == "--eval-replies") cfg.eval_replies_dir = next(arg.c_str());
    else if (arg == "--output-dir") cfg.output_dir = next(arg.c_str());
    else if (arg == "--verify-step0-export") verify_export_dir = next(arg.c_str());
    else if (arg == "--seq-len") cfg.seq_len = std::stoi(next(arg.c_str()));
    else if (arg == "--eval-seq-len") eval_seq_len = std::stoi(next(arg.c_str()));
    else if (arg == "--eval-max-windows") eval_max_windows = std::stoi(next(arg.c_str()));
    else if (arg == "--grad-accum") cfg.grad_accum = std::stoi(next(arg.c_str()));
    else if (arg == "--teacher-pack-mbs") cfg.teacher_pack_mbs = std::stoi(next(arg.c_str()));
    else if (arg == "--ac-stride") cfg.ac_stride = std::stoi(next(arg.c_str()));
    else if (arg == "--start-step") cfg.start_step = std::stoi(next(arg.c_str()));
    else if (arg == "--max-steps") cfg.max_steps = std::stoi(next(arg.c_str()));
    else if (arg == "--warmup-steps") cfg.warmup_steps = std::stoi(next(arg.c_str()));
    else if (arg == "--min-lr-ratio") cfg.min_lr_ratio = std::stof(next(arg.c_str()));
    else if (arg == "--eval-every") cfg.eval_every = std::stoi(next(arg.c_str()));
    else if (arg == "--save-every") cfg.save_every = std::stoi(next(arg.c_str()));
    else if (arg == "--resnap-every") cfg.resnap_every = std::stoi(next(arg.c_str()));
    else if (arg == "--seed") cfg.seed = std::stoi(next(arg.c_str()));
    else if (arg == "--no-train-codes") cfg.train_codes = false;
    else if (arg == "--no-eval-bf16-moe") cfg.eval_bf16_moe = false;
    else if (arg == "--export-f32-controllers") cfg.export_bf16_controllers = false;
    else if (arg == "--skip-input-sha-check") cfg.skip_input_sha_check = true;
    else if (arg == "--reload-target-kl") reload_target_kl = std::stod(next(arg.c_str()));
    else if (arg == "--reload-max-delta") reload_max_delta = std::stod(next(arg.c_str()));
    else if (arg == "--teacher-native-nvfp4") cfg.teacher_native_nvfp4 = true;
    else if (arg == "--skip-step0-verify") cfg.verify_step0 = false;
    else if (arg == "--profile-step") cfg.profile_step = std::stoi(next(arg.c_str()));
    else if (arg == "--allow-unsculpted-teacher") cfg.allow_unsculpted_teacher = true;
    else if (arg == "--kv-k-bits") cfg.kv_k_bits = std::stoi(next(arg.c_str()));
    else if (arg == "--kv-v-bits") cfg.kv_v_bits = std::stoi(next(arg.c_str()));
    else if (arg == "--lr-2b") cfg.lr_2b = std::stof(next(arg.c_str()));
    else if (arg == "--lr-scale") cfg.lr_scale = std::stof(next(arg.c_str()));
    else if (arg == "--lr-table") cfg.lr_table = std::stof(next(arg.c_str()));
    else if (arg == "--lr-controllers") cfg.lr_controllers = std::stof(next(arg.c_str()));
    else if (arg == "--lr-sconv") cfg.lr_sconv = std::stof(next(arg.c_str()));
    else if (arg == "--lr-queries") cfg.lr_queries = std::stof(next(arg.c_str()));
    else if (arg == "--hidden-align-weight") cfg.hidden_align_weight = std::stof(next(arg.c_str()));
    else if (arg == "--reverse-kl-weight") cfg.reverse_kl_weight = std::stof(next(arg.c_str()));
    else if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
    else { std::fprintf(stderr, "unknown arg: %s\n", arg.c_str()); print_usage(argv[0]); return 2; }
  }

  if (cfg.model_dir.empty() || cfg.fit_dir.empty()) {
    print_usage(argv[0]);
    return 2;
  }
  if (cfg.mode == RunMode::TrainLong || cfg.mode == RunMode::TrainPhase3) {
    cfg.train_codes = false;
    cfg.resnap_every = 0;
  }
  if (eval_seq_len <= 0 || eval_seq_len > 262144) {
    std::fprintf(stderr, "FATAL: --eval-seq-len (%d) must be in [1, 262144]\n", eval_seq_len);
    return 2;
  }
  cfg.eval_seq_len_max = eval_seq_len;
  if (cfg.mode == RunMode::TrainLong && !replay_packs_spec.empty()) {
    if (replay_seq_len <= 0 || replay_seq_len > cfg.seq_len || replay_grad_accum <= 0 || replay_every < 0) {
      std::fprintf(stderr, "FATAL: invalid replay params (seq=%d ga=%d every=%d, max_seq=%d)\n",
                   replay_seq_len, replay_grad_accum, replay_every, cfg.seq_len);
      return 2;
    }
  }

  TwoGpuEngine eng;
  struct EngineGuard {
    TwoGpuEngine &e;
    bool active = false;
    void close() {
      if (active) {
        active = false;
        try { e.shutdown(); } catch (...) {}
      }
    }
    ~EngineGuard() { close(); }
  } guard{eng, false};
  eng.init(cfg);
  guard.active = true;

  if (!verify_export_dir.empty()) {
    eng.export_checkpoint(verify_export_dir, false);
    verify_step0_export_identity(cfg.fit_dir, verify_export_dir);
  }

  if (cfg.mode == RunMode::Evaluate) {
    if (!cfg.eval_pack_dir.empty()) {
      EvalMetrics em = eng.evaluate_pack(cfg.eval_pack_dir, false, eval_seq_len, eval_max_windows, false, false);
      std::printf("[Eval BF16 raw] KL=%.6f CE=%.6f agree=%.2f%% toks=%lld time=%.2fs\n",
                  em.kl, em.ce, 100.0 * em.top1_agree, (long long)em.valid_tokens, em.wall_sec);
      if (reload_target_kl >= 0.0) {
        double dkl = std::fabs(em.kl - reload_target_kl);
        if (!std::isfinite(em.kl) || em.valid_tokens <= 0 || dkl > reload_max_delta) {
          std::fprintf(stderr, "FATAL Reload KL parity gate FAILED: got %.6f vs target %.6f (|delta|=%.6f > %.6f)\n",
                       em.kl, reload_target_kl, dkl, reload_max_delta);
          guard.close();
          return 1;
        }
        std::printf("[Reload Parity Gate] PASS: |delta_KL|=%.6f <= %.6f\n", dkl, reload_max_delta);
      } else if (cfg.verify_step0 &&
                 (!std::isfinite(em.kl) || em.valid_tokens <= 0 ||
                  std::fabs(em.kl - cfg.step0_expected_kl) > cfg.step0_max_delta)) {
        std::fprintf(stderr, "FATAL Step-0 KL gate FAILED: got %.6f (toks=%lld) vs %.6f +/- %.4f\n",
                     em.kl, (long long)em.valid_tokens, cfg.step0_expected_kl, cfg.step0_max_delta);
        guard.close();
        return 1;
      }
      if (cfg.kv_k_bits > 0 || cfg.kv_v_bits > 0) {
        EvalMetrics tq = eng.evaluate_pack(cfg.eval_pack_dir, true, eval_seq_len, eval_max_windows, false, false);
        std::printf("[Eval TQ-KV raw] KL=%.6f CE=%.6f agree=%.2f%% toks=%lld time=%.2fs\n",
                    tq.kl, tq.ce, 100.0 * tq.top1_agree, (long long)tq.valid_tokens, tq.wall_sec);
      }
    }
    if (!cfg.eval_replies_dir.empty()) {
      EvalMetrics er = eng.evaluate_pack(cfg.eval_replies_dir, false, eval_seq_len, eval_max_windows, false, false);
      std::printf("[Eval BF16 replies full] KL=%.6f CE=%.6f agree=%.2f%% toks=%lld time=%.2fs\n",
                  er.kl, er.ce, 100.0 * er.top1_agree, (long long)er.valid_tokens, er.wall_sec);
      EvalMetrics ea = eng.evaluate_pack(cfg.eval_replies_dir, false, eval_seq_len, eval_max_windows, false, true);
      std::printf("[Eval BF16 replies asst] KL=%.6f CE=%.6f agree=%.2f%% toks=%lld time=%.2fs\n",
                  ea.kl, ea.ce, 100.0 * ea.top1_agree, (long long)ea.valid_tokens, ea.wall_sec);
    }
    guard.close();
    return 0;
  }

  // ---- Training Loop ----
  if (cfg.start_step < 0 || cfg.start_step >= cfg.max_steps) {
    std::fprintf(stderr, "FATAL: --start-step (%d) must be in [0, max_steps=%d)\n", cfg.start_step, cfg.max_steps);
    guard.close();
    return 2;
  }
  if (cfg.verify_step0 && !cfg.eval_pack_dir.empty()) {
    const int mon_seq = std::min(eval_seq_len, cfg.seq_len);
    EvalMetrics s0 = eng.evaluate_pack(cfg.eval_pack_dir, false, mon_seq, eval_max_windows, false, false);
    std::printf("[Step-0 Monitor seq=%d] KL=%.6f CE=%.6f agree=%.2f%% toks=%lld time=%.2fs\n",
                mon_seq, s0.kl, s0.ce, 100.0 * s0.top1_agree, (long long)s0.valid_tokens, s0.wall_sec);
    // Only compare against 64K baseline when actually running at 64K; at 16K guard strictly against catastrophic wiring failure!
    const bool ok_s0 = std::isfinite(s0.kl) && s0.valid_tokens > 0 &&
                       ((mon_seq >= 65536) ? (std::fabs(s0.kl - cfg.step0_expected_kl) <= cfg.step0_max_delta)
                                           : (s0.kl <= 0.25));
    if (!ok_s0) {
      std::fprintf(stderr, "FATAL Step-0 monitor FAILED: seq=%d KL=%.6f toks=%lld\n",
                   mon_seq, s0.kl, (long long)s0.valid_tokens);
      guard.close();
      return 1;
    }
  }

  auto drop_set = load_drop_windows(drop_windows_path);
  const std::string primary_spec = curriculum_stages.empty() ? cfg.train_pack_list : curriculum_stages;
  CurriculumSampler sampler;
  sampler.open(primary_spec, stage_ends_csv, cfg.seq_len, cfg.seed, drop_set, cfg.fix_chat_role_parity);

  std::unique_ptr<CurriculumSampler> replay_sampler;
  if (cfg.mode == RunMode::TrainLong && !replay_packs_spec.empty() && replay_every > 0) {
    replay_sampler = std::make_unique<CurriculumSampler>();
    replay_sampler->open(replay_packs_spec, "", replay_seq_len, cfg.seed + 7777, drop_set, cfg.fix_chat_role_parity);
  }

  // 1-step background CPU prefetcher: copies next step's windows (~6.8 MB) off Modal FUSE mmap into
  // contiguous RAM while the 2 B200s compute the current step -> eliminates FUSE page-fault stalls!
  struct PrefetchedStep {
    bool is_replay = false;
    std::vector<std::vector<uint32_t>> ids;
    std::vector<std::vector<int32_t>>  lbl, pos;
    std::vector<std::vector<uint8_t>>  kr;
    std::vector<WindowView> r0_mbs, r1_mbs;
  };
  auto fetch_step = [&](int st_idx) -> PrefetchedStep {
    PrefetchedStep ps;
    ps.is_replay = (replay_sampler != nullptr) && (((st_idx + 1) % replay_every) == 0);
    int n_mb = ps.is_replay ? replay_grad_accum : cfg.grad_accum;
    CurriculumSampler &active = ps.is_replay ? *replay_sampler : sampler;
    ps.ids.resize(size_t(2 * n_mb));
    ps.lbl.resize(size_t(2 * n_mb));
    ps.pos.resize(size_t(2 * n_mb));
    ps.kr.resize(size_t(2 * n_mb));
    ps.r0_mbs.reserve(n_mb);
    ps.r1_mbs.reserve(n_mb);
    // Draw the exact 2*n_mb global batch windows, copy off FUSE mmap, then pair by (pure_ce, sum_len_sq)
    // across the 2 EP ranks so Rank 0 & Rank 1 hit global attention & DistillHead barriers together!
    const int n_tot = 2 * n_mb;
    struct WinItem {
      WindowView w;
      int is_pure_ce = 0;
      uint64_t quad_work = 0;
    };
    std::vector<WinItem> items(static_cast<size_t>(n_tot));
    std::vector<uint8_t> tmp_kr;
    for (int idx = 0; idx < n_tot; ++idx) {
      WindowView src = active.next_window(st_idx);
      ps.ids[idx].assign(src.input_ids, src.input_ids + src.seq_len);
      ps.lbl[idx].assign(src.labels, src.labels + src.seq_len);
      ps.pos[idx].assign(src.position_ids, src.position_ids + src.seq_len);
      ps.kr[idx].assign(src.kind_role, src.kind_role + src.seq_len);
      WindowView dst = src;
      dst.input_ids    = ps.ids[idx].data();
      dst.labels       = ps.lbl[idx].data();
      dst.position_ids = ps.pos[idx].data();
      dst.kind_role    = ps.kr[idx].data();
      // Exact doc layout & all_pure_ce matching upload_windows_to_rank bit-for-bit!
      const uint8_t *krp = ps.kr[idx].data();
      if (dst.fix_role_parity) {
        tmp_kr.assign(krp, krp + src.seq_len);
        repair_chat_role_parity(dst.input_ids, dst.position_ids, tmp_kr.data(), src.seq_len);
        krp = tmp_kr.data();
      }
      DocLayout dl = extract_doc_layout(dst.position_ids, krp, src.seq_len, 0);
      bool all_ce = true;
      const int eff_len = (dst.is_nonfinal_subslice && src.seq_len > 0) ? (src.seq_len - 1) : src.seq_len;
      for (int i = 0; i < eff_len; ++i) {
        uint8_t kr = krp[i];
        if (kr != ROLE_PAD_SENTINEL && kr != ROLE_DOC_END_SENTINEL &&
            dst.labels[i] >= 0 && dst.labels[i] < UNPADDED_VOCAB_SIZE) {
          if (eng.effective_role_weight(kr, dst.pure_ce) > 0.0f && eng.text_weight_lut[kr] < 1.0f) {
            all_ce = false;
            break;
          }
        }
      }
      items[idx] = {dst, all_ce ? 1 : 0, static_cast<uint64_t>(dl.sum_len_sq)};
    }
    std::sort(items.begin(), items.end(), [](const WinItem &a, const WinItem &b) {
      if (a.is_pure_ce != b.is_pure_ce) return a.is_pure_ce < b.is_pure_ce;
      return a.quad_work > b.quad_work;
    });
    // Deterministically shuffle pair order so long-doc pairs are uncorrelated with per-mb TQ-KV draws!
    std::vector<int> pair_order(static_cast<size_t>(n_mb));
    for (int m = 0; m < n_mb; ++m) pair_order[m] = m;
    std::mt19937_64 pair_rng(uint64_t(cfg.seed) + 31337ULL * uint64_t(st_idx));
    std::shuffle(pair_order.begin(), pair_order.end(), pair_rng);
    for (int k = 0; k < n_mb; ++k) {
      int m = pair_order[k];
      const WindowView &w0 = items[2 * m + (k & 1)].w;
      const WindowView &w1 = items[2 * m + (1 - (k & 1))].w;
      ps.r0_mbs.push_back(w0);
      ps.r1_mbs.push_back(w1);
    }
    return ps;
  };

  // Fast-forward curriculum & replay samplers deterministically to cfg.start_step (0 mmap reads!)
  if (cfg.start_step > 0) {
    for (int st_i = 0; st_i < cfg.start_step; ++st_i) {
      bool is_rep = (replay_sampler != nullptr) && (((st_i + 1) % replay_every) == 0);
      int n_mb = is_rep ? replay_grad_accum : cfg.grad_accum;
      CurriculumSampler &active = is_rep ? *replay_sampler : sampler;
      for (int idx = 0; idx < 2 * n_mb; ++idx) active.skip_window(st_i);
    }
    std::printf("[Resume] Fast-forwarded curriculum samplers to step %d / %d\n", cfg.start_step, cfg.max_steps);
  }

  EvalMetrics last_raw_eval{}, last_ema_eval{};
  int last_eval_step = -1;
  std::future<PrefetchedStep> next_fut;
  try {
    if (cfg.start_step < cfg.max_steps) {
      next_fut = std::async(std::launch::async, fetch_step, cfg.start_step);
    }
    for (int step = cfg.start_step; step < cfg.max_steps; ++step) {
      PrefetchedStep cur = next_fut.get();
      if (step + 1 < cfg.max_steps) {
        next_fut = std::async(std::launch::async, fetch_step, step + 1);
      }
      const bool is_replay = cur.is_replay;
      StepMetrics sm = eng.train_step(step, cur.r0_mbs, cur.r1_mbs);
      if (sm.resnap_sec > 0.0) {
        std::printf("[Step %4d/%d%s] loss=%.5f (kl=%.5f ce=%.5f hid=%.5f) gnorm=%.3f "
                    "step=%.3fs (t=%.2fs s=%.2fs opt=%.2fs rs=%.2fs) "
                    "resnap=(cert=%llu dp=%llu acc=%llu flips=%llu sat=%llu)\n",
                    step + 1, cfg.max_steps, is_replay ? " REPLAY" : "",
                    sm.total_loss, sm.kl_loss, sm.ce_loss, sm.hid_loss,
                    sm.grad_norm, sm.step_sec, sm.teacher_sec, sm.student_sec, sm.opt_sec, sm.resnap_sec,
                    (unsigned long long)sm.resnap_certified_rows, (unsigned long long)sm.resnap_dp_rows,
                    (unsigned long long)sm.resnap_accepted_rows, (unsigned long long)sm.resnap_flipped_codes,
                    (unsigned long long)sm.resnap_saturated_elems);
      } else {
        std::printf("[Step %4d/%d%s] loss=%.5f (kl=%.5f ce=%.5f hid=%.5f) gnorm=%.3f "
                    "step=%.3fs (t=%.2fs s=%.2fs opt=%.2fs rs=0.00s) resnap=(rows=0 flips=0)\n",
                    step + 1, cfg.max_steps, is_replay ? " REPLAY" : "",
                    sm.total_loss, sm.kl_loss, sm.ce_loss, sm.hid_loss,
                    sm.grad_norm, sm.step_sec, sm.teacher_sec, sm.student_sec, sm.opt_sec);
      }
      std::fflush(stdout);

      if (cfg.eval_every > 0 && ((step + 1) % cfg.eval_every == 0) && !cfg.eval_pack_dir.empty()) {
        last_raw_eval = eng.evaluate_pack(cfg.eval_pack_dir, false, std::min(eval_seq_len, cfg.seq_len), eval_max_windows, false, false);
        last_eval_step = step + 1;
        std::printf("[Eval step %d raw] KL=%.6f CE=%.6f agree=%.2f%% time=%.2fs\n",
                    step + 1, last_raw_eval.kl, last_raw_eval.ce, 100.0 * last_raw_eval.top1_agree, last_raw_eval.wall_sec);
        if (cfg.mode == RunMode::TrainPhase3) {
          last_ema_eval = eng.evaluate_pack(cfg.eval_pack_dir, false, std::min(eval_seq_len, cfg.seq_len), eval_max_windows, true, false);
          std::printf("[Eval step %d EMA] KL=%.6f CE=%.6f agree=%.2f%% time=%.2fs\n",
                      step + 1, last_ema_eval.kl, last_ema_eval.ce, 100.0 * last_ema_eval.top1_agree, last_ema_eval.wall_sec);
        }
      }
      // Skip intermediate save on the very last step (final export runs immediately after the loop — avoids 10 GB duplicate!).
      if (cfg.save_every > 0 && ((step + 1) % cfg.save_every == 0) && (step + 1 < cfg.max_steps) && !cfg.output_dir.empty()) {
        ExportMeta emeta{step + 1, cfg.max_steps,
                         (last_eval_step == step + 1) ? last_raw_eval.kl : -1.0,
                         (last_eval_step == step + 1) ? last_raw_eval.ce : -1.0,
                         (last_eval_step == step + 1) ? last_raw_eval.top1_agree : -1.0};
        eng.export_checkpoint(cfg.output_dir + "/step_" + std::to_string(step + 1), cfg.mode == RunMode::TrainPhase3, &emeta);
      }
    }
  } catch (const std::exception &ex) {
    if (next_fut.valid()) {
      try { next_fut.wait(); } catch (...) {}
    }
    std::fprintf(stderr, "FATAL training/prefetch error: %s\n", ex.what());
    guard.close();
    return 1;
  }

  if (!cfg.output_dir.empty()) {
    bool export_ema = false;
    ExportMeta fmeta{cfg.max_steps, cfg.max_steps, -1.0, -1.0, -1.0};
    if (cfg.mode == RunMode::TrainPhase3 && !cfg.eval_pack_dir.empty()) {
      EvalMetrics raw_m = (last_eval_step == cfg.max_steps)
          ? last_raw_eval
          : eng.evaluate_pack(cfg.eval_pack_dir, false, std::min(eval_seq_len, cfg.seq_len), eval_max_windows, false, false);
      EvalMetrics ema_m = (last_eval_step == cfg.max_steps)
          ? last_ema_eval
          : eng.evaluate_pack(cfg.eval_pack_dir, false, std::min(eval_seq_len, cfg.seq_len), eval_max_windows, true, false);
      if (!std::isfinite(raw_m.kl) || !std::isfinite(ema_m.kl) || raw_m.valid_tokens <= 0 || ema_m.valid_tokens <= 0) {
        std::fprintf(stderr, "FATAL Phase 3 final eval non-finite: raw=%.6f ema=%.6f\n", raw_m.kl, ema_m.kl);
        guard.close();
        return 1;
      }
      export_ema = (ema_m.kl <= raw_m.kl);
      const EvalMetrics &win_m = export_ema ? ema_m : raw_m;
      fmeta.eval_kl = win_m.kl; fmeta.eval_ce = win_m.ce; fmeta.eval_agree = win_m.top1_agree;
      std::printf("[Phase 3 Final Select] raw_KL=%.6f vs ema_KL=%.6f -> exporting %s\n",
                  raw_m.kl, ema_m.kl, export_ema ? "EMA" : "RAW");
    } else if (cfg.mode == RunMode::TrainPhase3) {
      export_ema = true;
    } else if (last_eval_step == cfg.max_steps) {
      fmeta.eval_kl = last_raw_eval.kl; fmeta.eval_ce = last_raw_eval.ce; fmeta.eval_agree = last_raw_eval.top1_agree;
    }
    eng.export_checkpoint(cfg.output_dir + "/final", export_ema, &fmeta);
  }
  guard.close();
  return 0;
}
