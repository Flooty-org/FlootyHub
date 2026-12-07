const HF_ENDPOINT = "https://huggingface.co"
const QUANT_PREFERENCE = ["Q4_K_M", "Q4_K_S", "Q4_0", "Q5_K_M", "Q5_K_S",
                          "Q6_K", "Q8_0", "BF16", "F16", "F32"]

struct HFFile
    filename::String
    size::Int64
    sha256::String
end

const _HF_CACHE = Dict{String,Vector{HFFile}}()
const _HF_CACHE_LOCK = ReentrantLock()

function hf_client()
    token = get(ENV, "HF_TOKEN", get(ENV, "HUGGING_FACE_HUB_TOKEN", ""))
    return isempty(token) ? HuggingFaceHub.client() :
           HuggingFaceHub.Client(; token = HuggingFaceHub.Token(token))
end

hf_repo(repo::AbstractString; revision::AbstractString = "") =
    HuggingFaceHub.Model(; id = String(repo),
                         revision = isempty(revision) ? nothing : String(revision))

is_draft_model_name(name::AbstractString) = occursin(r"dflash|dspark|dspine"i, String(name))

function hf_files(repo::AbstractString; revision::AbstractString = "")
    cache_key = isempty(revision) ? String(repo) : "$(repo)@$(revision)"
    lock(_HF_CACHE_LOCK) do
        haskey(_HF_CACHE, cache_key) && return _HF_CACHE[cache_key]
        model = try
            HuggingFaceHub.info(HuggingFaceHub.Model, String(repo);
                                revision = isempty(revision) ? nothing : String(revision),
                                client = hf_client())
        catch err
            error("Could not resolve Hugging Face repo '$(repo)': $(sprint(showerror, err)). " *
                  "Set HF_TOKEN for gated repositories.")
        end
        names = model.files
        if names === nothing && model.siblings !== nothing
            names = String[s.rfilename for s in model.siblings if s.rfilename !== nothing]
        end
        files = HFFile[HFFile(String(name), 0, "") for name in something(names, String[])]
        _HF_CACHE[cache_key] = files
        return files
    end
end

function is_model_gguf(f::HFFile)
    name = lowercase(f.filename)
    endswith(name, ".gguf") || return false
    is_draft_model_name(name) && return false
    occursin("mmproj", name) && return false
    occursin("-of-", name) && return false
    occursin("imatrix", name) && return false
    return true
end

function select_hf_file(files::Vector{HFFile}, tag::AbstractString)
    candidates = filter(is_model_gguf, files)
    isempty(candidates) && return nothing
    tag = strip(String(tag))
    if endswith(lowercase(tag), ".gguf")
        exact = filter(f -> lowercase(f.filename) == lowercase(tag) ||
                           lowercase(basename(f.filename)) == lowercase(tag), candidates)
        isempty(exact) || return first(sort(exact; by = f -> f.size))
    end
    if !isempty(tag)
        exact = filter(candidates) do f
            q = quant_from_filename(basename(f.filename))
            !isempty(q) && (q == uppercase(tag) || q == uppercase(replace(tag, '-' => '_')))
        end
        isempty(exact) || return first(sort(exact; by = f -> f.size))
    end
    for pref in QUANT_PREFERENCE
        matches = filter(f -> quant_from_filename(basename(f.filename)) == pref, candidates)
        isempty(matches) || return first(sort(matches; by = f -> f.size))
    end
    return first(sort(candidates; by = f -> f.size))
end

function available_quants(files::Vector{HFFile})
    quants = sort!(unique!([quant_from_filename(basename(f.filename))
                            for f in files if is_model_gguf(f) && !isempty(quant_from_filename(basename(f.filename)))]))
    return quants
end

function hf_download_url(repo::AbstractString, filename::AbstractString;
                         revision::AbstractString = "")
    file = replace(String(filename), " " => "%20", "#" => "%23", "?" => "%3F")
    rev = isempty(revision) ? "main" : String(revision)
    return "$(HF_ENDPOINT)/$(repo)/resolve/$(rev)/$(file)?download=true"
end

function download_hf_file(repo::AbstractString, file::HFFile;
                          progress = nothing, revision::AbstractString = "")
    paths = ensure_hub!()
    dest = joinpath(paths.tmp, "download-$(slugify(basename(file.filename)))-$(time_ns())")
    name = basename(file.filename)
    progress !== nothing && progress("Downloading $(name) ($(human_bytes(file.size)))")
    total_expected = file.size
    last_pct = Ref(-1)
    last_time = Ref(0.0)
    spinner = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    function dl_progress(total::Integer, now::Integer)
        expected = total > 0 ? total : total_expected
        frac = expected > 0 ? clamp(Float64(now) / Float64(expected), 0.0, 1.0) : 0.0
        pct = round(Int, frac * 100)
        nowtime = time()
        if nowtime - last_time[] >= 0.1 || now >= expected || pct != last_pct[]
            last_time[] = nowtime
            last_pct[] = pct
            width = 32
            filled = clamp(round(Int, frac * width), 0, width)
            bar = repeat("#", filled) * repeat(" ", width - filled)
            chars = collect(spinner)
            frame = chars[1 + mod(round(Int, time() * 10), length(chars))]
            printed = " " * frame * " downloading " * name * " [" * bar * "] " *
                      string(round(frac * 100; digits = 1)) * "%  " *
                      human_bytes(now) * "/" * human_bytes(expected)
            print(stderr, "\r", rpad(printed, 100))
            flush(stderr)
        end
    end
    try
        cached = HuggingFaceHub.file_download(hf_repo(repo; revision = revision),
                                              file.filename;
                                              client = hf_client(),
                                              progress = dl_progress)
        _copy_or_link!(cached, dest)
        if !isempty(file.sha256)
            actual = sha256_file(dest)
            actual == lowercase(file.sha256) ||
                error("SHA-256 mismatch for $(file.filename): expected $(file.sha256), got $(actual)")
        end
        println(stderr)
        return dest
    catch
        println(stderr)
        isfile(dest) && rm(dest; force = true)
        rethrow()
    end
end

function _copy_or_link!(source::AbstractString, target::AbstractString)
    isfile(source) || error("model bundle file not found: $(source)")
    try
        Base.Filesystem.hardlink(source, target)
    catch
        cp(source, target; force = true)
    end
    return target
end

function _find_bundle_model(dir::AbstractString)
    primary = joinpath(dir, "model.gguf")
    isfile(primary) && return primary
    candidates = filter(readdir(dir)) do name
        lower = lowercase(name)
        endswith(lower, ".gguf") && !occursin("mmproj", lower) &&
            !is_draft_model_name(name)
    end
    isempty(candidates) && return nothing
    return joinpath(dir, first(sort(candidates)))
end

function _find_bundle_file(dir::AbstractString, names::Vararg{String})
    for name in names
        path = joinpath(dir, name)
        isfile(path) && return path
    end
    return nothing
end

"""
    create_model_artifact!(; model, name, repo, revision, quant, mmproj, draft,
                           template, system, defaults, capabilities, files, ...)

Create a content-addressed Julia artifact directory for a model bundle. The
bundle contains `model.gguf`, optional `mmproj.gguf`/`draft.gguf`, optional
`template.txt`, and `model.toml` metadata. No tarball is created:
`create_artifact` writes the directory and computes its tree hash directly.
"""
function create_model_artifact!(; model::AbstractString,
                                name::AbstractString,
                                repo::AbstractString = "",
                                revision::AbstractString = "",
                                quant::AbstractString = "",
                                mmproj::AbstractString = "",
                                draft::AbstractString = "",
                                template::AbstractString = "",
                                system::AbstractString = "",
                                defaults::Dict{String,String} = Dict{String,String}(),
                                capabilities::Vector{String} = String[],
                                files::Vector{ModelFileRef} = ModelFileRef[],
                                family::AbstractString = "unknown",
                                parameters::AbstractString = "",
                                license::AbstractString = "",
                                main_sha256::AbstractString = "",
                                progress = nothing)
    model = abspath(String(model))
    isfile(model) || error("model file not found: $(model)")
    mmproj = isempty(mmproj) ? "" : abspath(String(mmproj))
    draft = isempty(draft) ? "" : abspath(String(draft))
    template = isempty(template) ? "" : abspath(String(template))

    main_files = isempty(files) ? ModelFileRef[] : copy(files)
    if isempty(main_files)
        repo_file = ""
        url = ""
        if !isempty(repo)
            repo_file = basename(model)
            url = hf_download_url(repo, repo_file; revision = revision)
        end
        push!(main_files, ModelFileRef(;
            role = "main",
            name = "model.gguf",
            repo = repo,
            repo_file = repo_file,
            url = url,
            size = Int64(filesize(model)),
            sha256 = String(main_sha256),
        ))
    end

    meta = ModelArtifact(;
        name = String(name),
        repo = String(repo),
        revision = String(revision),
        quant = String(quant),
        main = "model.gguf",
        mmproj = isempty(mmproj) ? "" : "mmproj.gguf",
        draft = isempty(draft) ? "" : "draft.gguf",
        template = isempty(template) ? "" : "template.txt",
        system = String(system),
        defaults = copy(defaults),
        capabilities = copy(capabilities),
        files = main_files,
        family = String(family),
        parameters = String(parameters),
        license = String(license),
    )

    progress !== nothing && progress("Creating Julia artifact ...")
    hash = Pkg.Artifacts.create_artifact() do dir
        _copy_or_link!(model, joinpath(dir, "model.gguf"))
        isempty(mmproj) || _copy_or_link!(mmproj, joinpath(dir, "mmproj.gguf"))
        isempty(draft) || _copy_or_link!(draft, joinpath(dir, "draft.gguf"))
        isempty(template) || _copy_or_link!(template, joinpath(dir, "template.txt"))
    end

    tree = bytes2hex(hash.bytes)
    bind_model_artifact!(name, tree; meta = meta)
    progress !== nothing && progress("Created artifact $(first(tree, 12))")
    return tree
end

function install_model_file!(source::AbstractString, name::AbstractString;
                                artifact_file::AbstractString = "model.gguf",
                                repo::AbstractString = "",
                                revision::AbstractString = "",
                                quant::AbstractString = "",
                                mmproj::AbstractString = "",
                                draft::AbstractString = "",
                                template::AbstractString = "",
                                files::Vector{ModelFileRef} = ModelFileRef[],
                                progress = nothing)
    return create_model_artifact!(; model = source, name = name,
                                  repo = repo, revision = revision, quant = quant,
                                  mmproj = mmproj, draft = draft,
                                  template = template, files = files,
                                  progress = progress)
end

function install_artifact_file!(source::AbstractString, name::AbstractString;
                                progress = nothing)
    return create_model_artifact!(; model = source, name = name,
                                  progress = progress)
end

function pull_model(spec::AbstractString; quant::AbstractString = "",
                    name::AbstractString = "", revision::AbstractString = "",
                    force::Bool = false, progress = nothing)
    paths = ensure_hub!()
    repo, tag = split_model_spec(spec)
    requested = isempty(quant) ? tag : quant
    aliases = load_aliases()
    is_alias = haskey(aliases, lowercase(String(spec)))
    model_name = isempty(name) ? (is_alias ? String(spec) : "") : String(name)

    if !force && !isempty(model_name)
        existing = model_entry(model_name)
        if existing !== nothing && model_available(existing)
            progress !== nothing && progress("$(model_name) is already installed")
            return existing
        end
    end

    progress !== nothing && progress("Resolving $(repo) ...")
    files = hf_files(repo; revision = revision)
    hf_file = select_hf_file(files, requested)
    if hf_file === nothing
        quants = join(available_quants(files), ", ")
        error("No GGUF file found for '$(repo)'" *
              (isempty(requested) ? "" : " with tag '$(requested)'") *
              (isempty(quants) ? "" : ". Available quantizations: $(quants)"))
    end

    if !force
        for existing in installed_models()
            (existing.repo == repo && existing.file == hf_file.filename &&
             model_available(existing)) || continue
            path = model_path(existing)
            if isempty(existing.sha256) || sha256_file(path) == existing.sha256
                progress !== nothing &&
                    progress("$(existing.name) is already installed for $(repo) ($(existing.quant)); skipping download")
                return existing
            end
            progress !== nothing &&
                progress("artifact for $(existing.name) is corrupt (sha256 mismatch); re-downloading")
        end
    end

    quant_name = quant_from_filename(basename(hf_file.filename))
    isempty(quant_name) && (quant_name = uppercase(requested))
    isempty(model_name) && (model_name = default_model_name(repo, quant_name))
    model_name = unique_model_name(model_name, repo)

    downloaded = download_hf_file(repo, hf_file; progress = progress,
                                  revision = revision)
    try
        sha = isempty(hf_file.sha256) ? sha256_file(downloaded) : hf_file.sha256
        file_ref = ModelFileRef(;
            role = "main",
            name = "model.gguf",
            repo = String(repo),
            repo_file = hf_file.filename,
            url = hf_download_url(repo, hf_file.filename; revision = revision),
            size = Int64(filesize(downloaded)),
            sha256 = sha,
        )
        tree = install_model_file!(downloaded, model_name;
                                   repo = repo, revision = revision,
                                   quant = quant_name, files = [file_ref],
                                   progress = progress)
        entry = ModelEntry(;
            name = String(model_name),
            repo = String(repo),
            file = hf_file.filename,
            quant = quant_name,
            size = Int64(filesize(downloaded)),
            sha256 = sha,
            tree = String(tree),
            artifact_file = "model.gguf",
            family = family_from_filename(hf_file.filename),
            parameters = params_from_filename(hf_file.filename),
            revision = String(revision),
            created_at = now_rfc3339(),
            source = "huggingface",
        )
        register_model!(entry)
        progress !== nothing && progress("Installed $(model_name)")
        return entry
    finally
        rm(downloaded; force = true)
    end
end

function import_model!(path::AbstractString; name::AbstractString = "",
                       progress = nothing, compute_sha::Bool = true,
                       mmproj::AbstractString = "", draft::AbstractString = "",
                       template::AbstractString = "", repo::AbstractString = "",
                       revision::AbstractString = "",
                       defaults_override::Dict{String,String} = Dict{String,String}())
    isfile(path) || isdir(path) || error("Model file or directory not found: $(path)")
    source = abspath(String(path))
    meta = ModelArtifact()
    system = ""
    defaults = Dict{String,String}()
    capabilities = String[]
    files = ModelFileRef[]
    family = "unknown"
    parameters = ""
    metadata_file_name = ""

    if isdir(source)
        metadata_path = _find_bundle_file(source, "model.toml")
        if metadata_path !== nothing
            metadata_file_name = "model.toml"
            meta = read_model_metadata(metadata_path)
            files = copy(meta.files)
            repo = meta.repo
            revision = meta.revision
            system = meta.system
            defaults = copy(meta.defaults)
            capabilities = copy(meta.capabilities)
            family = meta.family
            parameters = meta.parameters
        end
        model_file = if !isempty(meta.main) && isfile(joinpath(source, meta.main))
            joinpath(source, meta.main)
        else
            _find_bundle_model(source)
        end
        if model_file === nothing && !isempty(meta.main)
            candidate = joinpath(source, meta.main)
            isfile(candidate) && (model_file = candidate)
        end
        model_file === nothing && error("no .gguf model found in $(source)")
        model_file = abspath(model_file)
        isempty(mmproj) &&
            (mmproj = something(_find_bundle_file(source, "mmproj.gguf", "mmproj-model.gguf"), ""))
        isempty(draft) &&
            (draft = something(_find_bundle_file(source, "draft.gguf"), ""))
        isempty(template) &&
            (template = something(_find_bundle_file(source, "template.txt", "template.jinja", "chat_template.txt"), ""))
        isempty(mmproj) && !isempty(meta.mmproj) &&
            (mmproj = something(_find_bundle_file(source, meta.mmproj), ""))
        isempty(draft) && !isempty(meta.draft) &&
            (draft = something(_find_bundle_file(source, meta.draft), ""))
        isempty(template) && !isempty(meta.template) &&
            (template = something(_find_bundle_file(source, meta.template), ""))
    else
        model_file = source
    end

    filename = basename(model_file)
    quant_name = quant_from_filename(filename)
    isempty(quant_name) && (quant_name = "GGUF")
    model_name = isempty(name) ?
                 default_model_name(splitext(filename)[1], quant_name) :
                 String(name)
    sha = compute_sha ? sha256_file(model_file) : ""

    if isempty(files)
        push!(files, ModelFileRef(;
            role = "main",
            name = "model.gguf",
            repo = String(repo),
            repo_file = isempty(repo) ? "" : filename,
            url = isempty(repo) ? "" : hf_download_url(repo, filename; revision = revision),
            size = Int64(filesize(model_file)),
            sha256 = sha,
        ))
    else
        for i in eachindex(files)
            files[i].role == "main" || continue
            files[i] = ModelFileRef(;
                role = "main",
                name = "model.gguf",
                repo = isempty(files[i].repo) ? String(repo) : files[i].repo,
                repo_file = isempty(files[i].repo_file) ?
                            (isempty(repo) ? "" : filename) : files[i].repo_file,
                url = isempty(files[i].url) && !isempty(repo) ?
                      hf_download_url(repo, filename; revision = revision) :
                      files[i].url,
                size = Int64(filesize(model_file)),
                sha256 = isempty(sha) ? files[i].sha256 : sha,
            )
        end
    end

    merge!(defaults, defaults_override)

    tree = create_model_artifact!(; model = model_file, name = model_name,
                                  repo = repo, revision = revision, quant = quant_name,
                                  mmproj = mmproj, draft = draft,
                                  template = template, system = system,
                                  defaults = defaults, capabilities = capabilities,
                                  files = files, family = family,
                                  parameters = parameters, main_sha256 = sha,
                                  progress = progress)
    entry = ModelEntry(;
        name = model_name,
        repo = String(repo),
        file = filename,
        quant = quant_name,
        size = Int64(filesize(model_file)),
        sha256 = sha,
        tree = String(tree),
        artifact_file = "model.gguf",
        metadata_file = metadata_file_name,
        mmproj_file = isempty(mmproj) ? "" : "mmproj.gguf",
        draft_file = isempty(draft) ? "" : "draft.gguf",
        template_file = isempty(template) ? "" : "template.txt",
        system = system,
        model_defaults = defaults,
        capabilities = capabilities,
        family = family,
        parameters = parameters,
        revision = String(revision),
        created_at = now_rfc3339(),
        source = isdir(source) ? "bundle" : "import",
    )
    register_model!(entry)
    progress !== nothing && progress("Imported $(model_name)")
    return entry
end

function remove_model!(name::AbstractString)
    entry = model_entry(name)
    entry === nothing && return false
    ok = unregister_model!(name)
    ok || return false

    tree = entry.tree
    hash = artifact_hash_from_tree(tree)
    if hash !== nothing
        unbind_model_artifact!(name)
        still_used = any(e -> e.name != name && e.tree == tree, installed_models())
        if !still_used
            dir = artifact_path_for(tree)
            if dir !== nothing
                try
                    Pkg.Artifacts.remove_artifact(hash)
                catch
                    rm(dir; recursive = true, force = true)
                end
            end
        end
    end

    rm(model_storage_dir(name); recursive = true, force = true)
    try
        remove_kv_cache!(name)
    catch err
        @debug "could not remove KV cache" model = name exception = err
    end
    return true
end

"""
    migrate_model_storage!(; pull_missing = false, progress = nothing)

Move legacy file-backed registry entries into content-addressed Julia artifact
bundles. With `pull_missing`, also re-download entries whose file is gone,
preserving their roles. Returns `(migrated, repaired, missing, failed)` counts.
"""
function migrate_model_storage!(; pull_missing::Bool = false, progress = nothing)
    migrated = repaired = missing = failed = 0
    for entry in installed_models()
        if model_bundle_dir(entry) !== nothing
            model_path(entry) === nothing && begin
                missing += 1
                progress !== nothing &&
                    progress("missing $(entry.name) (artifact bundle is incomplete)")
            end
            continue
        end

        path = try
            model_path(entry)
        catch
            nothing
        end
        if path !== nothing
            try
                tree = create_model_artifact!(;
                    model = path, name = entry.name,
                    repo = entry.repo, revision = entry.revision,
                    quant = entry.quant,
                    mmproj = "", draft = "", template = "",
                    system = entry.system,
                    defaults = copy(entry.model_defaults),
                    capabilities = copy(entry.capabilities),
                    family = entry.family, parameters = entry.parameters,
                    progress = progress)
                entry.tree = String(tree)
                entry.artifact_file = "model.gguf"
                register_model!(entry)
                migrated += 1
                progress !== nothing && progress("migrated $(entry.name)")
            catch err
                failed += 1
                progress !== nothing &&
                    progress("could not migrate $(entry.name): $(sprint(showerror, err))")
            end
        elseif pull_missing && !isempty(entry.repo)
            try
                old_roles = copy(entry.roles)
                old_source = entry.source
                new_entry = pull_model(entry.repo; quant = entry.quant,
                                       revision = entry.revision,
                                       name = entry.name, force = true,
                                       progress = progress)
                new_entry.roles = old_roles
                isempty(old_source) || (new_entry.source = old_source)
                register_model!(new_entry)
                repaired += 1
            catch err
                failed += 1
                progress !== nothing &&
                    progress("could not re-download $(entry.name): $(sprint(showerror, err))")
            end
        else
            missing += 1
            progress !== nothing &&
                progress("missing $(entry.name) (artifact gone; pass --pull to re-download)")
        end
    end
    return (migrated = migrated, repaired = repaired, missing = missing,
            failed = failed)
end

function clean_tmp!()
    paths = ensure_hub!()
    removed = 0
    for f in readdir(paths.tmp; join = true)
        try
            if isdir(f)
                rm(f; recursive = true, force = true)
            else
                rm(f; force = true)
            end
            removed += 1
        catch
        end
    end
    return removed
end


function _scan_model_files(dir::AbstractString; recursive::Bool = false)
    files = String[]
    if recursive
        for (root, _, names) in walkdir(String(dir))
            for name in names
                endswith(lowercase(name), ".gguf") || continue
                push!(files, joinpath(root, name))
            end
        end
    else
        for name in readdir(String(dir))
            endswith(lowercase(name), ".gguf") || continue
            is_draft_model_name(name) && continue
            push!(files, joinpath(String(dir), name))
        end
    end
    filter!(path -> !occursin("mmproj", lowercase(basename(path))), files)
    sort!(files)
    return files
end

function scan_models!(dir::AbstractString; recursive::Bool = false,
                      dry_run::Bool = false, progress = nothing)
    isdir(dir) || error("model directory not found: $(dir)")
    files = _scan_model_files(dir; recursive = recursive)
    existing = installed_models()
    imported = skipped = failed = 0
    for path in files
        fname = basename(path)
        size = filesize(path)
        duplicate = any(e -> e.file == fname && e.size == size, existing)
        if !duplicate
            for entry in existing
                model_file = model_path(entry)
                model_file === nothing && continue
                try
                    if samefile(model_file, path)
                        duplicate = true
                        break
                    end
                catch
                end
            end
        end
        if duplicate
            skipped += 1
            progress !== nothing && progress("skip $(fname)")
            continue
        end
        if dry_run
            imported += 1
            progress !== nothing && progress("would import $(fname)")
            continue
        end
        try
            import_model!(path; progress = progress, compute_sha = false)
            imported += 1
        catch err
            failed += 1
            progress !== nothing && progress("failed $(fname): $(sprint(showerror, err))")
        end
    end
    return (imported = imported, skipped = skipped, failed = failed)
end

function verify_model!(entry::ModelEntry)
    path = model_path(entry)
    path === nothing && return :missing
    isempty(strip(entry.sha256)) && return :unverified
    return sha256_file(path) == lowercase(strip(entry.sha256)) ? :ok : :stale
end
