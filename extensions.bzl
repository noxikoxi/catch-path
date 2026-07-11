def _libtorch_repo_impl(repository_ctx):
    os_name = repository_ctx.os.name.lower()
    is_mac = "mac" in os_name

    env_path = repository_ctx.getenv("LIBTORCH_PATH")
    if env_path:
        path = env_path
    elif is_mac:
        # Homebrew's `pytorch` formula ships the libtorch C++ library.
        result = repository_ctx.execute(["brew", "--prefix", "pytorch"])
        if result.return_code != 0:
            fail("Could not locate LibTorch: `brew --prefix pytorch` failed. " +
                 "Install it with `brew install pytorch`, or set LIBTORCH_PATH.")
        path = result.stdout.strip()
    else:
        path = "/opt/libtorch"

    cuda_lib_path = "/opt/cuda/lib"
    lib_ext = "dylib" if is_mac else "so"

    # Symlinks for directories in libtorch
    repository_ctx.symlink(path + "/include", "include")
    repository_ctx.symlink(path + "/lib", "lib")
    repository_ctx.symlink(path + "/share", "share")

    # No CUDA on macOS (Apple Silicon/Intel); only probe for it elsewhere.
    has_cuda = (not is_mac) and repository_ctx.path(path + "/libtorch_cuda.so").exists

    cuda_linkopts = []
    if has_cuda:
        cuda_linkopts = [
            "-ltorch_cuda",
            "-lc10_cuda",
            "-lnvrtc",
        ]

    all_linkopts = [
        "-L" + path + "/lib",
        "-Wl,-rpath," + path + "/lib",
        "-ltorch",
        "-ltorch_cpu",
        "-lc10",
    ] + cuda_linkopts

    if has_cuda:
        all_linkopts += [
            "-L" + cuda_lib_path,
            "-Wl,-rpath," + cuda_lib_path,
        ]

    repository_ctx.file("BUILD", """
cc_library(
    name = "libtorch",
    srcs = glob(
            ["lib/*.{lib_ext}*"],
            exclude = [
                "lib/libtorch_python.{lib_ext}*",
                "lib/libnnapi_backend.{lib_ext}*",
            ],
        ),
    hdrs = glob([
        "include/**/*.h",
        "include/**/*.hpp",
    ]),
    includes = [
        "include",
        "include/torch/csrc/api/include",
    ],
    linkopts = {opts},
    visibility = ["//visibility:public"],
)
""".format(opts = all_linkopts, lib_ext = lib_ext))

# Extension definition
libtorch_sdk = repository_rule(
    implementation = _libtorch_repo_impl,
    local = True,
    environ = ["LIBTORCH_PATH"],
)

def _libtorch_extension_impl(module_ctx):
    libtorch_sdk(name = "libtorch")

libtorch = module_extension(
    implementation = _libtorch_extension_impl,
)
