#pragma once

#include "sample.h"

#include <functional>
#include <memory>
#include <string>

namespace mistral5 {

class Engine;
class Tokenizer;
class VisionEncoder;

struct ServerOptions {
    std::string    host             = "127.0.0.1";
    int            port             = 4850;
    std::string    model_alias      = "mistral5-nano-95b";
    std::string    api_key;
    std::string    default_effort   = "high"; // low, high, max
    int            mtp_draft        = 1;      // 0..3 (default 1 = fastest on 3-way 4090+3060+CPU)
    bool           cache_rebalance  = true;
    SampleParams   default_sampling;          // defaults: temp=1.0, top_p=1.0, min_p=0.005
    bool           has_default_seed = false;  // true if --seed was explicitly passed
    bool           lazy             = false;  // start at 0 MiB VRAM/model RAM; hot-load on first request
    int            idle_unload_sec  = 0;      // >0: unload engine + vision & reset CUDA after N idle seconds
    int            max_slots        = 1;      // configured continuous-batching slots (1..kMaxSlots)
    int            max_ctx          = 32768;  // configured max context length per slot
    bool           kv_q8            = false;  // configured Q8_0 KV cache
    bool           kv_paged         = false;  // configured GPU Clock-LRU paged KV cache
    bool           use_gpu1         = true;   // whether GPU 1 may be used by Engine
    bool           vision_enabled   = false;  // whether --vision is enabled and supported by checkpoint
};

int run_server(std::function<std::unique_ptr<Engine>()> make_engine,
               std::function<std::unique_ptr<VisionEncoder>()> make_vision,
               const Tokenizer& tok,
               const ServerOptions& opts);

} // namespace mistral5
