
"True when the HTTP peer has closed the socket (FIN/RST), via poll()."
function _socket_gone(http)
    try
        raw = HTTP.Connections.getrawstream(http.stream)
        sock = HTTP.IOExtras.tcpsocket(raw)
        sock === nothing && return false
        pfd = Vector{UInt8}(undef, 8)
        GC.@preserve pfd unsafe_store!(Ptr{RawFD}(pointer(pfd)), Base.fd(sock), 1)
        unsafe_store!(Ptr{Int16}(pointer(pfd) + 4), Int16(0x1), 1)
        unsafe_store!(Ptr{Int16}(pointer(pfd) + 6), Int16(0), 1)
        n = GC.@preserve pfd ccall(:poll, Cint, (Ptr{Cvoid}, Culong, Cint), pfd, 1, 0)
        n <= 0 && return false
        revents = unsafe_load(Ptr{Int16}(pointer(pfd) + 6))
        (revents & 0x18) != 0 && return true   # POLLHUP | POLLERR
        if (revents & 0x01) != 0
            buf = Vector{UInt8}(undef, 1)
            m = ccall(:recv, Cint, (Cint, Ptr{Cvoid}, Csize_t, Cint),
                      Base.fd(sock), buf, 1, 0x02 | 0x40)
            m == 0 && return true
            m < 0 && return !(Base.Libc.errno() in (11, 4))
        end
        return false
    catch
        return false
    end
end

const HUB_VERSION = "0.1.0"

"Expand a leading `~/` or literal \$HOME/ in a configured path."
function expand_home(path::AbstractString)
    s = String(path)
    startswith(s, "~/") && return joinpath(homedir(), s[3:end])
    startswith(s, "\$HOME/") && return joinpath(homedir(), s[7:end])
    return s
end

hub_home() = get(ENV, "FLOOTYHUB_HOME", joinpath(homedir(), ".julia", "flootyhub"))

function hub_paths()
    home = hub_home()
    return (
        home = home,
        registry = joinpath(home, "registry"),
        artifacts = joinpath(home, "Artifacts.toml"),
        blobs = joinpath(home, "blobs", "sha256"),
        models = joinpath(home, "models"),
        cache = joinpath(home, "cache"),
        tmp = joinpath(home, "tmp"),
        logs = joinpath(home, "logs"),
    )
end

function ensure_hub!()
    p = hub_paths()
    for d in (p.home, p.blobs, p.tmp, p.logs, p.models, p.registry, p.cache)
        isdir(d) || mkpath(d)
    end
    return p
end

function slugify(s::AbstractString)
    out = replace(String(s), r"[^A-Za-z0-9._-]+" => "_")
    out = replace(out, r"_+" => "_")
    return strip(out, '_')
end

function now_rfc3339()
    return Dates.format(Dates.now(Dates.UTC), "yyyy-mm-ddTHH:MM:SS.sssZ")
end

function atomic_write(path::AbstractString, data::AbstractString)
    dir = dirname(path)
    isdir(dir) || mkpath(dir)
    tmp = tempname(dir)
    open(tmp, "w") do io
        write(io, data)
    end
    mv(tmp, path; force = true)
    return path
end

function sha256_file(path::AbstractString)
    return bytes2hex(open(SHA.sha256, path))
end

function sha256_string(s::AbstractString)
    return bytes2hex(SHA.sha256(s))
end

function human_bytes(n::Integer)
    n < 1024 && return "$(n) B"
    units = ("KiB", "MiB", "GiB", "TiB")
    x = Float64(n)
    for u in units
        x /= 1024
        x < 1024 && return string(round(x, digits = 1), " ", u)
    end
    return string(round(x, digits = 1), " TiB")
end

function parse_size_token(s::AbstractString)
    m = match(r"(\d+(?:\.\d+)?)\s*([KMGT])(?:B)?", uppercase(String(s)))
    m === nothing && return 0
    value = parse(Float64, m.captures[1])
    mult = Dict("K" => 1000, "M" => 1_000_000, "G" => 1_000_000_000,
                "T" => 1_000_000_000_000)[m.captures[2]]
    return round(Int, value * mult)
end

function json_body(body::AbstractString)
    isempty(strip(body)) && return Dict{String,Any}()
    return JSON.parse(body; dicttype = Dict{String,Any})
end

json_get(obj, key, default = nothing) = json_get(obj, String(key), default)
json_get(obj, key::AbstractString, default = nothing) = try
    get(obj, String(key), default)
catch
    default
end

function as_string(::Nothing, default::AbstractString = "")
    return String(default)
end
function as_string(x::AbstractString, default::AbstractString = "")
    return String(x)
end
function as_string(x::Symbol, default::AbstractString = "")
    return String(x)
end
function as_string(x, default::AbstractString = "")
    return string(x)
end

function as_int(::Nothing, default::Int = 0)
    return default
end
function as_int(x::Integer, default::Int = 0)
    return Int(x)
end
function as_int(x::AbstractFloat, default::Int = 0)
    return round(Int, x)
end
function as_int(x, default::Int = 0)
    return Int(x)
end

function as_bool(::Nothing, default::Bool = false)
    return default
end
function as_bool(x::Bool, default::Bool = false)
    return x
end
function as_bool(x, default::Bool = false)
    return Bool(x)
end

function _append_stops!(x, out::Vector{String})
    if x isa AbstractString
        value = String(x)
        isempty(value) || push!(out, value)
    elseif x isa AbstractVector
        for item in x
            _append_stops!(item, out)
        end
    end
    return out
end

function as_stops(x)
    return _append_stops!(x, String[])
end

function strip_provider_prefix(name::AbstractString)
    s = String(name)
    return startswith(s, "llamacpp:") ? s[length("llamacpp:") + 1:end] : s
end

const DEFAULT_HUB_PORT = 4434

function default_port()
    return parse(Int, get(ENV, "FLOOTYHUB_PORT", string(DEFAULT_HUB_PORT)))
end

function default_host()
    return get(ENV, "FLOOTYHUB_HOST", "127.0.0.1")
end

function openai_base_url(host::AbstractString = default_host(),
                         port::Integer = default_port())
    h = host == "0.0.0.0" ? "127.0.0.1" : String(host)
    return "http://$(h):$(Int(port))/v1"
end

function quant_from_filename(filename::AbstractString)
    up = uppercase(String(filename))
    m = match(r"(IQ\d+_[A-Z0-9_]+|Q\d+_K_[A-Z0-9]+|Q\d+_K|Q\d+_\d+|Q\d+|BF16|FP16|F16|F32)", up)
    return m === nothing ? "" : String(m.captures[1])
end

function params_from_filename(filename::AbstractString)
    up = uppercase(String(filename))
    found = ""
    for m in eachmatch(r"(?<![A-Z0-9.])(\d+(?:\.\d+)?)([BM])(?![A-Z0-9])", up)
        found = m.captures[1] * m.captures[2]
    end
    return found
end

function family_from_filename(filename::AbstractString)
    f = lowercase(String(filename))
    for (pat, fam) in ((r"qwen", "qwen"), (r"llama", "llama"), (r"smollm", "smollm"),
                       (r"gemma", "gemma"), (r"phi", "phi"), (r"mistral", "mistral"),
                       (r"deepseek", "deepseek"), (r"granite", "granite"))
        occursin(pat, f) && return fam
    end
    return "unknown"
end
