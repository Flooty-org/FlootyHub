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

function hf_headers()
    token = get(ENV, "HF_TOKEN", get(ENV, "HUGGING_FACE_HUB_TOKEN", ""))
    headers = Pair{String,String}["User-Agent" => "FlootyHub/$(HUB_VERSION)"]
    isempty(token) || push!(headers, "Authorization" => "Bearer $(token)")
    return headers
end

function hf_api_url(repo::AbstractString)
    return "$(HF_ENDPOINT)/api/models/$(repo)?blobs=true"
end

function hf_model_info(repo::AbstractString)
    tmp = joinpath(ensure_hub!().tmp, "hf-$(slugify(repo))-$(time_ns()).json")
    try
        Downloads.download(hf_api_url(repo), tmp; headers = hf_headers())
        return JSON3.read(read(tmp, String))
    catch err
        error("Could not resolve Hugging Face repo '$(repo)': $(sprint(showerror, err)). " *
              "Set HF_TOKEN for gated repositories.")
    finally
        isfile(tmp) && rm(tmp; force = true)
    end
end

function hf_files(repo::AbstractString)
    lock(_HF_CACHE_LOCK) do
        haskey(_HF_CACHE, repo) && return _HF_CACHE[repo]
        info = hf_model_info(repo)
        files = HFFile[]
        for s in get(info, :siblings, ())
            filename = as_string(json_get(s, :rfilename, ""))
            isempty(filename) && continue
            size = as_int(json_get(s, :size, 0))
            sha = ""
            lfs = json_get(s, :lfs, nothing)
            if lfs !== nothing
                sha = as_string(json_get(lfs, :sha256, ""))
                size = as_int(json_get(lfs, :size, size))
                isempty(sha) && (sha = as_string(json_get(lfs, :oid, "")))
            end
            push!(files, HFFile(filename, Int64(size), lowercase(sha)))
        end
        _HF_CACHE[repo] = files
        return files
    end
end

function is_model_gguf(f::HFFile)
    name = lowercase(f.filename)
    endswith(name, ".gguf") || return false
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

function hf_download_url(repo::AbstractString, filename::AbstractString)
    file = replace(String(filename), " " => "%20", "#" => "%23", "?" => "%3F")
    return "$(HF_ENDPOINT)/$(repo)/resolve/main/$(file)?download=true"
end

function download_hf_file(repo::AbstractString, file::HFFile; progress = nothing)
    paths = ensure_hub!()
    dest = joinpath(paths.tmp, "download-$(slugify(basename(file.filename)))-$(time_ns())")
    name = basename(file.filename)
    progress !== nothing && progress("Downloading $(name) ($(human_bytes(file.size)))")
    tmp = dest * ".part"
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
            chars = collect(spinner); frame = chars[1 + mod(round(Int, time() * 10), length(chars))]
            printed = " " * frame * " downloading " * name * " [" * bar * "] " *
                      string(round(frac * 100; digits = 1)) * "%  " *
                      human_bytes(now) * "/" * human_bytes(expected)
            print(stderr, "\r", rpad(printed, 100))
            flush(stderr)
        end
    end
    try
        Downloads.download(hf_download_url(repo, file.filename), tmp;
                           headers = hf_headers(), progress = dl_progress)
        actual = sha256_file(tmp)
        if !isempty(file.sha256) && actual != file.sha256
            error("SHA-256 mismatch for $(file.filename): expected $(file.sha256), got $(actual)")
        end
        println(stderr)
        mv(tmp, dest; force = true)
        return dest
    finally
        println(stderr)
        isfile(tmp) && rm(tmp; force = true)
    end
end

function install_model_file!(source::AbstractString, name::AbstractString;
                                artifact_file::AbstractString = "model.gguf",
                                progress = nothing)
    paths = ensure_hub!()
    target_dir = model_storage_dir(name)
    mkpath(target_dir)
    target = joinpath(target_dir, artifact_file)
    progress !== nothing && progress("Installing model ...")
    try
        Base.Filesystem.hardlink(source, target)
    catch
        progress !== nothing && progress("Copying model ($(human_bytes(filesize(source)))) ...")
        cp(source, target; force = true)
    end
    progress !== nothing && progress("Installed $(basename(target_dir))")
    return target
end

function install_artifact_file!(source::AbstractString, name::AbstractString;
                                progress = nothing)
    paths = ensure_hub!()
    staging = mktempdir(paths.tmp; prefix = "stage-")
    target = joinpath(staging, "model.gguf")
    try
        try
            Base.Filesystem.hardlink(source, target)
        catch
            cp(source, target; force = true)
        end
        tarball = joinpath(paths.tmp, "artifact-$(slugify(name))-$(time_ns()).tar.gz")
        progress !== nothing && progress("Packing Julia artifact ...")
        run(pipeline(addenv(`tar -czf $tarball -C $staging .`, "COPYFILE_DISABLE" => "1")))
        tree = bytes2hex(Pkg.GitTools.tree_hash(staging))
        hash = Base.SHA1(hex2bytes(tree))
        if artifact_path_for(tree) === nothing
            progress !== nothing && progress("Installing artifact $(first(tree, 12)) ...")
            sha = sha256_file(tarball)
            installed = Pkg.Artifacts.download_artifact(hash, "file://" * tarball, sha;
                                                        verbose = false)
            installed === true ||
                error("Failed to install Julia artifact for $(name): $(installed)")
            artifact_path_for(tree) === nothing &&
                error("Julia artifact for $(name) is missing after install")
        end
        rm(tarball; force = true)
        # Bind to the package's Artifacts.toml so Pkg.gc() does not remove it.
        artifact_toml = paths.artifacts
        isfile(artifact_toml) || touch(artifact_toml)
        try
            Pkg.Artifacts.bind_artifact!(artifact_toml, name, hash; force = true)
        catch err
            @warn "Could not bind artifact in Artifacts.toml" exception = (err, catch_backtrace())
        end
        return tree
    finally
        isdir(staging) && rm(staging; recursive = true, force = true)
    end
end

function pull_model(spec::AbstractString; quant::AbstractString = "",
                    name::AbstractString = "", force::Bool = false,
                    progress = nothing)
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
    files = hf_files(repo)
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

    downloaded = download_hf_file(repo, hf_file; progress = progress)
    try
        install_model_file!(downloaded, model_name; progress = progress)
        entry = ModelEntry(;
            name = String(model_name),
            repo = String(repo),
            file = hf_file.filename,
            quant = quant_name,
            size = Int64(filesize(downloaded)),
            sha256 = isempty(hf_file.sha256) ? sha256_file(downloaded) : hf_file.sha256,
            tree = "",
            artifact_file = "model.gguf",
            family = family_from_filename(hf_file.filename),
            parameters = params_from_filename(hf_file.filename),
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
                       progress = nothing)
    isfile(path) || error("Model file not found: $(path)")
    filename = basename(String(path))
    quant_name = quant_from_filename(filename)
    isempty(quant_name) && (quant_name = "GGUF")
    model_name = isempty(name) ?
                 default_model_name(splitext(filename)[1], quant_name) :
                 String(name)
    install_model_file!(String(path), model_name; progress = progress)
    entry = ModelEntry(;
        name = model_name,
        repo = "",
        file = filename,
        quant = quant_name,
        size = Int64(filesize(path)),
        sha256 = sha256_file(path),
        tree = "",
        artifact_file = "model.gguf",
        family = family_from_filename(filename),
        parameters = params_from_filename(filename),
        created_at = now_rfc3339(),
        source = "import",
    )
    register_model!(entry)
    progress !== nothing && progress("Imported $(model_name)")
    return entry
end

function remove_model!(name::AbstractString)
    entry = model_entry(name)
    entry === nothing && return false
    ok = unregister_model!(name)
    ok && rm(model_storage_dir(name); recursive = true, force = true)
    return ok
end

"""
    migrate_model_storage!(; pull_missing = false, progress = nothing)

Move artifact-backed entries into the file store. With `pull_missing`, also
re-download entries whose artifact file is gone, preserving their roles.
Returns `(migrated, repaired, missing, failed)` counts.
"""
function migrate_model_storage!(; pull_missing::Bool = false, progress = nothing)
    migrated = repaired = missing = failed = 0
    for entry in installed_models()
        path = try
            model_path(entry)
        catch
            nothing
        end
        if path !== nothing && !isempty(entry.tree)
            target_dir = model_storage_dir(entry.name)
            mkpath(target_dir)
            target = joinpath(target_dir, "model.gguf")
            try
                abspath(path) == abspath(target) || cp(path, target; force = true)
                entry.tree = ""
                entry.artifact_file = "model.gguf"
                register_model!(entry)
                migrated += 1
                progress !== nothing && progress("migrated $(entry.name)")
            catch err
                failed += 1
                progress !== nothing &&
                    progress("could not migrate $(entry.name): $(sprint(showerror, err))")
            end
        elseif path === nothing
            if pull_missing && !isempty(entry.repo)
                try
                    old_roles = copy(entry.roles)
                    old_source = entry.source
                    new_entry = pull_model(entry.repo; quant = entry.quant,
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
