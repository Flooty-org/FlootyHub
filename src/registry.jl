const REGISTRY_LOCK = ReentrantLock()

Base.@kwdef mutable struct ModelEntry
    name::String = ""
    repo::String = ""
    file::String = ""
    quant::String = ""
    size::Int64 = 0
    sha256::String = ""
    tree::String = ""
    artifact_file::String = "model.gguf"
    family::String = "unknown"
    parameters::String = ""
    created_at::String = ""
    source::String = ""
    # Model roles are user data, not inferred from vendor names. `decision`
    # and `speech` are listed separately by `flootyhub list`; an untagged
    # model behaves as `chat`.
    roles::Vector{String} = String[]
end

StructTypes.StructType(::Type{ModelEntry}) = StructTypes.Mutable()

Base.@kwdef mutable struct ModelRegistry <: AbstractPersistable
    id::String = "models"
    models::Vector{ModelEntry} = ModelEntry[]
end

StructTypes.StructType(::Type{ModelRegistry}) = StructTypes.Mutable()

registry_backend() = JSONBackend(hub_paths().registry)

function load_registry()
    registry = load(registry_backend(), ModelRegistry, "models")
    return registry === nothing ? ModelRegistry() : registry
end

function save_registry!(registry::ModelRegistry)
    save!(registry_backend(), registry)
    return registry
end

function registry_models()
    return lock(REGISTRY_LOCK) do
        registry = load_registry()
        Dict{String,ModelEntry}(entry.name => entry for entry in registry.models)
    end
end

function model_entry(name::AbstractString)
    registry = load_registry()
    exact = findfirst(e -> e.name == String(name), registry.models)
    exact !== nothing && return registry.models[exact]
    match = findfirst(e -> e.repo == String(name) && model_available(e), registry.models)
    match !== nothing && return registry.models[match]
    ci = findfirst(e -> lowercase(e.repo) == lowercase(String(name)) && model_available(e),
                   registry.models)
    ci !== nothing && return registry.models[ci]
    return nothing
end

function register_model!(entry::ModelEntry)
    lock(REGISTRY_LOCK) do
        registry = load_registry()
        idx = findfirst(e -> e.name == entry.name, registry.models)
        if idx === nothing
            push!(registry.models, entry)
        else
            registry.models[idx] = entry
        end
        save_registry!(registry)
    end
    return entry
end

function unregister_model!(name::AbstractString)
    return lock(REGISTRY_LOCK) do
        registry = load_registry()
        before = length(registry.models)
        filter!(e -> e.name != String(name), registry.models)
        length(registry.models) == before && return false
        save_registry!(registry)
        true
    end
end

function artifact_path_for(tree::AbstractString)
    isempty(tree) && return nothing
    hash = try
        Base.SHA1(hex2bytes(tree))
    catch
        return nothing
    end
    dir = Pkg.Artifacts.artifact_path(hash)
    return isdir(dir) ? dir : nothing
end

function model_storage_dir(name::AbstractString)
    safe = replace(String(name), ":" => "_", "/" => "_", "\\" => "_")
    safe = replace(safe, r"[^A-Za-z0-9._-]+" => "_")
    isempty(safe) && (safe = "model")
    return joinpath(hub_paths().models, safe)
end

function model_path(entry::ModelEntry)
    # Prefer the new file-based storage (immune to Pkg.gc()).
    dir = model_storage_dir(entry.name)
    path = joinpath(dir, entry.artifact_file)
    isfile(path) && return path
    # Backward compat: old entries stored as Julia artifacts.
    isempty(entry.tree) && return nothing
    hash = try
        Base.SHA1(hex2bytes(entry.tree))
    catch
        return nothing
    end
    artdir = Pkg.Artifacts.artifact_path(hash)
    isdir(artdir) || return nothing
    path = joinpath(artdir, entry.artifact_file)
    return isfile(path) ? path : nothing
end

function model_available(entry::ModelEntry)
    return model_path(entry) !== nothing
end

function model_record(entry::ModelEntry; extra...)
    return (; (f => getfield(entry, f) for f in fieldnames(ModelEntry))..., extra...)
end

function installed_models()
    return lock(REGISTRY_LOCK) do
        sort!(copy(load_registry().models); by = m -> m.name)
    end
end

"Registry entries whose GGUF file is actually present (file storage or artifact)."
function available_models()
    return [entry for entry in installed_models() if model_available(entry)]
end

function alias_file()
    return joinpath(@__DIR__, "..", "Aliases.toml")
end

function user_alias_file()
    return joinpath(hub_home(), "Aliases.toml")
end

function load_aliases()
    aliases = Dict{String,String}()
    for file in (alias_file(), user_alias_file())
        isfile(file) || continue
        data = try
            TOML.parsefile(file)
        catch err
            @warn "Could not parse aliases" path = file exception = err
            continue
        end
        for (k, v) in get(data, "aliases", Dict{String,Any}())
            aliases[lowercase(String(k))] = String(v)
        end
    end
    return aliases
end

function split_model_spec(spec::AbstractString)
    s = String(spec)
    aliases = load_aliases()
    target = get(aliases, lowercase(s), s)
    idx = findlast(':', target)
    if idx === nothing
        return (target, "")
    end
    return (target[1:prevind(target, idx)], target[nextind(target, idx):end])
end

function default_model_name(repo::AbstractString, quant::AbstractString)
    base = lowercase(last(split(String(repo), '/')))
    base = replace(base, r"_gguf$"i => "")
    base = replace(base, '_' => '-')
    tag = isempty(quant) ? "latest" : lowercase(String(quant))
    return "$(base):$(tag)"
end

function unique_model_name(name::AbstractString, repo::AbstractString)
    existing = model_entry(name)
    if existing === nothing || existing.repo == repo
        return String(name)
    end
    return "$(slugify(repo)):$(existing.quant)"
end
