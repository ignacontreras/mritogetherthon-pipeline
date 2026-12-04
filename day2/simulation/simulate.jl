# Simulation stage (headless): sequence.seq + placenta phantom (ivs + outer, flow in the intervillous space) -> raw.mrd
# usage: julia --project=<env with KomaMRI, KomaMRIFiles, CUDA> simulate.jl SEQ.seq PHANTOM_DIR OUT.mrd [gpu=true]
using KomaMRI, KomaMRIFiles
gpu_ok = try
    @eval using CUDA
    CUDA.functional()
catch
    false
end

seq_path, phantom_dir, out_path = ARGS[1], ARGS[2], ARGS[3]
use_gpu = length(ARGS) < 4 || ARGS[4] != "false"

ivs   = read_phantom(joinpath(phantom_dir, "ivs.phantom"))
outer = read_phantom(joinpath(phantom_dir, "outer.phantom"))
@info "phantoms" ivs=length(ivs) outer=length(outer)
placenta = ivs + outer
placenta.y .-= (maximum(placenta.y) + minimum(placenta.y)) / 2      # centre in y, like the Day 2 notebook
placenta.name = "placenta"

seq = read_seq(seq_path)
@info "sequence" duration=dur(seq) blocks=length(seq) NVolumes=get(seq.DEF, "NVolumes", missing)
sys = Scanner()
params = Dict{String,Any}("gpu" => use_gpu && gpu_ok, "precision" => "f32", "Nthreads" => Threads.nthreads(), "return_type" => "raw")
t0 = time()
raw = simulate(placenta, seq, sys; sim_params=params)
@info "simulated" seconds=round(time() - t0; digits=1) profiles=length(raw.profiles)
mkpath(dirname(abspath(out_path)))
KomaMRIFiles.save(ISMRMRDFile(out_path), raw)
@info "written" out_path
