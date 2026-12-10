module FlootyHub

using Dates
import FlootyLlamaCpp
import FlootyStreams
using FlootyStreams: set_llamacpp_base_url!
using FlootyAbstract: AbstractPersistable, save!, load
using FlootyPersistence: JSONBackend
using HTTP
using HuggingFaceHub
using JSON
import NamedPorts
import Pkg
using SHA
using Sockets
import StructUtils
using TOML
using UUIDs

include("util.jl")
include("namedports.jl")
include("registry.jl")
include("metadata.jl")
include("kvcache.jl")
include("store.jl")
include("slots.jl")
include("engine.jl")
include("server.jl")
include("cli.jl")
include("integration.jl")

export ModelEntry, ModelRegistry, model_record,
       register_model!, unregister_model!, pull_model, import_model!, remove_model!,
       installed_models, available_models, model_entry, migrate_model_storage!,
       model_path, model_bundle_dir, model_bundle_file, model_available,
       model_metadata, model_system, model_defaults,
       ModelArtifact, ModelFileRef, read_model_metadata,
       kv_cache_key, save_kv_cache!, load_kv_cache!, remove_kv_cache!, kv_cache_slots, clear_kv_cache!,
       create_model_artifact!, bind_model_artifact!, artifact_binding_name, load_aliases, split_model_spec, hf_files,
       scan_models!, verify_model!,
       select_hf_file, default_host, default_port, openai_base_url,
       Engine, ModelHost, host_engine!, close_engine!, touch!, unload_idle!, unload_model!, preload_model!, reload_model!,
       model_context_window, model_max_tokens,
       engine_live_settings,
       chat_prompt, generate_text,
       SlotManager, SLOT_MANAGER, configure_slots!, acquire_slot!, release_slot!, slot_snapshot,
       run_chat, serve_hub, request_options, run_cli, HUB_VERSION,
       HUB_NAMED_PORT, named_port_url, register_named_port!, remap_named_port!,
       resolve_named_port_url, stop_hub, hub_api_url,
       downloadedModels, registerWithFlooty!, hub_openai_url,
       ensure_flootyhub_server!,
       loaded_model_names, hub_loading_status


# Entry point for PackageCompiler apps (see PackageCompiler `create_app`).
function julia_main()::Cint
    return Cint(run_cli(ARGS))
end

# Entry point for JuliaC apps (`juliac --output-exe`); JuliaC expects `@main`.
function (@main)(args::Vector{String})::Cint
    return Cint(run_cli(args))
end
end
