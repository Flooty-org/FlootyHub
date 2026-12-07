# Model folders and dependency graph.
#
# Large GGUFs live in ~/.julia/flootyhub/models/<model>/ rather than in the
# Julia artifact depot (which Pkg.gc() reclaims). Each folder carries a
# model.toml manifest describing the main file and optional related weights:
#   - shards: additional GGUF shards (must keep their -000NN-of-000NN names)
#   - ple:    prompt-lookup-embedding / engram shards (llama-server --ple)
#   - draft:  draft models used for speculative decoding; a value may be a
#             filename in this folder or the name of another registered model.

const MODEL_MANIFEST = "model.toml"

model_folder(name::AbstractString) = joinpath(hub_paths().models, slugify(String(name)))

function manifest_path(name::AbstractString)
    return joinpath(model_folder(name), MODEL_MANIFEST)
end

manifest_path(entry::ModelEntry) = manifest_path(entry.name)

function _manifest_list(data, key::AbstractString)
    value = get(data, key, String[])
    value isa AbstractString && return String[String(value)]
    return String[String(v) for v in value]
end

function read_model_manifest(name::AbstractString)
    path = manifest_path(name)
    isfile(path) || return nothing
    local data
    try
        data = TOML.parsefile(path)
    catch
        return nothing
    end
    main = String(get(data, "main", ""))
    defaults = Dict{String,String}(
        String(k) => String(v) for (k, v) in get(data, "defaults", Dict{String,Any}())
    )
    return (
        name = String(get(data, "name", String(name))),
        main = main,
        shards = _manifest_list(data, "shards"),
        ple = _manifest_list(data, "ple"),
        draft = _manifest_list(data, "draft"),
        defaults = defaults,
    )
end

read_model_manifest(entry::ModelEntry) = read_model_manifest(entry.name)

"""
    write_model_manifest!(name, main; shards, ple, draft, defaults)

Write (or refresh) the manifest in a model's folder. Paths are relative to
that folder when possible, absolute otherwise.
"""
function write_model_manifest!(name::AbstractString, main::AbstractString;
                               shards::AbstractVector{<:AbstractString} = String[],
                               ple::AbstractVector{<:AbstractString} = String[],
                               draft::AbstractVector{<:AbstractString} = String[],
                               defaults::AbstractDict = Dict{String,String}())
    folder = model_folder(name)
    mkpath(folder)
    relative(path) = begin
        p = String(path)
        startswith(p, folder * "/") ? p[length(folder)+2:end] : basename(p)
    end
    data = Dict{String,Any}(
        "name" => String(name),
        "main" => relative(main),
        "shards" => String[relative(p) for p in shards],
        "ple" => String[relative(p) for p in ple],
        "draft" => String[String(p) for p in draft],
        "defaults" => Dict{String,String}(String(k) => String(v) for (k, v) in defaults),
    )
    path = joinpath(folder, MODEL_MANIFEST)
    open(path, "w") do io
        TOML.print(io, data)
    end
    return path
end

"""
    model_graph(name) -> NamedTuple | nothing

Resolve a model and its optional related weights into concrete paths. Draft
entries that name another registered model are resolved recursively.
"""
function model_graph(name::AbstractString; _seen::Set{String} = Set{String}())
    node = read_model_manifest(name)
    node === nothing && return nothing
    String(name) in _seen && return nothing
    seen = union(_seen, Set([String(name)]))
    folder = model_folder(name)
    resolve(path) = isabspath(path) ? String(path) : joinpath(folder, String(path))

    main = resolve(node.main)
    shards = [resolve(p) for p in node.shards]
    ple = [resolve(p) for p in node.ple]
    drafts = NamedTuple{(:name, :path),Tuple{String,String}}[]
    for item in node.draft
        isempty(item) && continue
        path = resolve(item)
        if isfile(path)
            push!(drafts, (name = item, path = path))
        else
            child = model_graph(item; _seen = seen)
            child !== nothing && push!(drafts, (name = item, path = child.main))
        end
    end
    return (
        name = String(name),
        main = main,
        shards = shards,
        ple = ple,
        draft = drafts,
        defaults = node.defaults,
    )
end

model_graph(entry::ModelEntry) = model_graph(entry.name)

# All files that make up a model and its optional related weights.
graph_files(graph) = filter(isfile, vcat([graph.main], graph.shards, graph.ple,
                                         [d.path for d in graph.draft]))
