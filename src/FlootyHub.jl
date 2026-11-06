module FlootyHub

using Dates
using Downloads
import FlootyLlamaCpp
using FlootyStreams: set_llamacpp_base_url!
using FlootyAbstract: AbstractPersistable, save!, load
using FlootyPersistence: JSONBackend
using HTTP
using JSON3
import NamedPorts
import Pkg
using SHA
using Sockets
using StructTypes
using TOML
using UUIDs

include("util.jl")
include("namedports.jl")
include("registry.jl")
include("store.jl")
include("engine.jl")
include("server.jl")
include("cli.jl")
include("integration.jl")

export ModelEntry, ModelRegistry, model_record,
       register_model!, unregister_model!, pull_model, import_model!, remove_model!,
       installed_models, available_models, model_entry, migrate_model_storage!,
       model_path, model_available, load_aliases, split_model_spec, hf_files,
       select_hf_file, default_host, default_port, openai_base_url,
       Engine, ModelHost, host_engine!, close_engine!, touch!, unload_idle!,
       chat_prompt, generate_text,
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
