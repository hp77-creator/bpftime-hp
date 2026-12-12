// SPDX-License-Identifier: MIT
// Unmodified target executable for macOS DYLD_INSERT_LIBRARIES testing.
// Links neither bpftime nor Frida: receives probes solely via dynamic
// injection at process startup (main executable) or after a late dlopen().
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <iostream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

extern "C" __attribute__((noinline, visibility("default"))) uint64_t
bpftime_macos_dyld_local_compute(uint64_t a, uint64_t b)
{
	asm volatile("" : "+r"(a), "+r"(b) : : "memory");
	return a * 10 + b;
}

int main(int argc, char **argv)
{
	if (argc < 2) {
		std::cerr << "usage: macos_dyld_target <offset|local|fork|dlopen> ...\n";
		return 2;
	}
	const std::string mode = argv[1];
	if (mode == "offset") {
		Dl_info info{};
		if (dladdr(reinterpret_cast<const void *>(
				   &bpftime_macos_dyld_local_compute),
			   &info) == 0 ||
		    !info.dli_fbase) {
			return 3;
		}
		const uint64_t off =
			reinterpret_cast<uintptr_t>(
				&bpftime_macos_dyld_local_compute) -
			reinterpret_cast<uintptr_t>(info.dli_fbase);
		std::cout << off << "\n";
		return 0;
	}

	uint32_t iterations = 50;
	using compute_fn_t = uint64_t (*)(uint64_t, uint64_t);
	compute_fn_t fn = nullptr;
	void *dl_handle = nullptr;

	if (mode == "local" || mode == "fork") {
		if (argc > 2)
			iterations = static_cast<uint32_t>(std::stoul(argv[2]));
		fn = &bpftime_macos_dyld_local_compute;
	} else if (mode == "dlopen") {
		if (argc < 3) {
			std::cerr << "dlopen mode requires dylib_path\n";
			return 2;
		}
		if (argc > 3)
			iterations = static_cast<uint32_t>(std::stoul(argv[3]));
		dl_handle = dlopen(argv[2], RTLD_NOW);
		if (!dl_handle) {
			std::cerr << "dlopen failed: " << dlerror() << "\n";
			return 3;
		}
		fn = reinterpret_cast<compute_fn_t>(
			dlsym(dl_handle, "bpftime_macos_demo_compute"));
		if (!fn) {
			std::cerr << "dlsym failed: " << dlerror() << "\n";
			dlclose(dl_handle);
			return 3;
		}
	} else {
		std::cerr << "unknown mode: " << mode << "\n";
		return 2;
	}

	if (mode == "fork") {
		pid_t child = ::fork();
		if (child < 0)
			return 5;
		if (child == 0) {
			// Child must survive cleanly without corrupting parent.
			for (uint64_t i = 1; i <= 5; ++i) {
				if (fn(i, 3) != i * 10 + 3)
					_exit(6);
			}
			_exit(0);
		}
		int st = 0;
		if (::waitpid(child, &st, 0) != child || !WIFEXITED(st) ||
		    WEXITSTATUS(st) != 0)
			return 7;
	}

	for (uint64_t i = 1; i <= iterations; ++i) {
		const uint64_t ret = fn(i, 3);
		if (ret != i * 10 + 3) {
			std::cerr << "unexpected return value\n";
			if (dl_handle)
				dlclose(dl_handle);
			return 4;
		}
	}

	const char *used = std::getenv("BPFTIME_USED");
	std::cout << "TARGET_OK used=" << (used ? used : "0") << "\n";
	if (dl_handle)
		dlclose(dl_handle);
	return 0;
}
