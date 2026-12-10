Base.@kwdef struct ModelFileRef
    role::String = "main"
    name::String = ""
    repo::String = ""
    repo_file::String = ""
    url::String = ""
    size::Int64 = 0
    sha256::String = ""
end

"""
Artifact metadata for a Flooty model bundle. The canonical copy is stored as
custom keys in the artifact's `Artifacts.toml` entry; `model.toml` remains as a
portable fallback for bundles moved between machines.
"""
Base.@kwdef struct ModelArtifact
    name::String = ""
    repo::String = ""
    revision::String = ""
    quant::String = ""
    main::String = "model.gguf"
    mmproj::String = ""
    draft::String = ""
    template::String = ""
    system::String = ""
    defaults::Dict{String,String} = Dict{String,String}()
    capabilities::Vector{String} = String[]
    files::Vector{ModelFileRef} = ModelFileRef[]
    family::String = "unknown"
    parameters::String = ""
    license::String = ""
end

function _model_file_ref_dict(f::ModelFileRef)
    return Dict{String,Any}(
        "role" => f.role,
        "name" => f.name,
        "repo" => f.repo,
        "repo_file" => f.repo_file,
        "url" => f.url,
        "size" => Int64(f.size),
        "sha256" => f.sha256,
    )
end

function _model_file_ref(data::AbstractDict)
    getstr(key, default = "") = String(get(data, key, default))
    return ModelFileRef(;
        role = getstr("role", "main"),
        name = getstr("name"),
        repo = getstr("repo"),
        repo_file = getstr("repo_file"),
        url = getstr("url"),
        size = Int64(get(data, "size", 0)),
        sha256 = getstr("sha256"),
    )
end

function model_metadata_dict(meta::ModelArtifact)
    return Dict{String,Any}(
        "name" => meta.name,
        "repo" => meta.repo,
        "revision" => meta.revision,
        "quant" => meta.quant,
        "main" => meta.main,
        "mmproj" => meta.mmproj,
        "draft" => meta.draft,
        "template" => meta.template,
        "system" => meta.system,
        "defaults" => Dict{String,Any}(String(k) => String(v) for (k, v) in meta.defaults),
        "capabilities" => String[String(c) for c in meta.capabilities],
        "files" => Any[_model_file_ref_dict(f) for f in meta.files],
        "family" => meta.family,
        "parameters" => meta.parameters,
        "license" => meta.license,
    )
end

function _model_artifact_from_meta(data::AbstractDict; name::AbstractString = "")
    files = ModelFileRef[_model_file_ref(f) for f in get(data, "files", Any[])]
    defaults = Dict{String,String}(
        String(k) => String(v) for (k, v) in get(data, "defaults", Dict{String,Any}())
    )
    capabilities = String[String(c) for c in get(data, "capabilities", Any[])]
    getstr(key, default = "") = String(get(data, key, default))
    return ModelArtifact(;
        name = isempty(name) ? getstr("name") : String(name),
        repo = getstr("repo"),
        revision = getstr("revision"),
        quant = getstr("quant"),
        main = getstr("main", "model.gguf"),
        mmproj = getstr("mmproj"),
        draft = getstr("draft"),
        template = getstr("template"),
        system = getstr("system"),
        defaults = defaults,
        capabilities = capabilities,
        files = files,
        family = getstr("family", "unknown"),
        parameters = getstr("parameters"),
        license = getstr("license"),
    )
end

function read_model_metadata(path::AbstractString)
    return _model_artifact_from_meta(TOML.parsefile(String(path)))
end

"""
Bind a model's content hash and metadata into `Artifacts.toml`. Julia's
`bind_artifact!` only writes the hash/download stanza; we write the full table
directly so `artifact_meta()` can read the model-specific fields back.
"""
function bind_model_artifact!(name::AbstractString, tree::AbstractString;
                              meta::ModelArtifact = ModelArtifact())
    hash = artifact_hash_from_tree(tree)
    hash === nothing && error("invalid artifact tree hash for model '$(name)': $(tree)")
    paths = ensure_hub!()
    artifact_toml = paths.artifacts
    isfile(artifact_toml) || touch(artifact_toml)
    # Keep Pkg's usage bookkeeping (artifact_usage.toml) so `Pkg.gc()` does not
    # reclaim an in-use model artifact.
    Pkg.Artifacts.bind_artifact!(artifact_toml, artifact_binding_name(name), hash;
                                force = true)
    data = TOML.parsefile(artifact_toml)
    entry = model_metadata_dict(meta)
    entry["name"] = String(name)
    entry["git-tree-sha1"] = String(tree)
    data[artifact_binding_name(name)] = entry
    tmp = tempname(dirname(artifact_toml))
    try
        open(tmp, "w") do io
            TOML.print(io, data)
        end
        mv(tmp, artifact_toml; force = true)
    finally
        isfile(tmp) && rm(tmp; force = true)
    end
    return hash
end

function model_metadata(entry::ModelEntry)
    paths = hub_paths()
    meta = Pkg.Artifacts.artifact_meta(artifact_binding_name(entry.name),
                                       paths.artifacts)
    meta !== nothing && return _model_artifact_from_meta(meta; name = entry.name)

    artdir = model_bundle_dir(entry)
    if artdir !== nothing && !isempty(entry.metadata_file)
        path = joinpath(artdir, entry.metadata_file)
        isfile(path) && return read_model_metadata(path)
    end

    files = ModelFileRef[]
    if !isempty(entry.artifact_file)
        repo_file = entry.file
        url = if !isempty(entry.repo) && !isempty(repo_file)
            hf_download_url(entry.repo, repo_file; revision = entry.revision)
        else
            ""
        end
        push!(files, ModelFileRef(;
            role = "main",
            name = entry.artifact_file,
            repo = entry.repo,
            repo_file = repo_file,
            url = url,
            size = entry.size,
            sha256 = entry.sha256,
        ))
    end
    return ModelArtifact(;
        name = entry.name,
        main = expand_home(entry.artifact_file),
        mmproj = isempty(entry.mmproj_file) ? "" : expand_home(entry.mmproj_file),
        draft = isempty(entry.draft_file) ? "" : expand_home(entry.draft_file),
        template = isempty(entry.template_file) ? "" : expand_home(entry.template_file),
        repo = entry.repo,
        revision = entry.revision,
        quant = entry.quant,
        system = entry.system,
        defaults = copy(entry.model_defaults),
        capabilities = copy(entry.capabilities),
        files = files,
        family = entry.family,
        parameters = entry.parameters,
    )
end

model_system(entry::ModelEntry) = model_metadata(entry).system
model_defaults(entry::ModelEntry) = model_metadata(entry).defaults