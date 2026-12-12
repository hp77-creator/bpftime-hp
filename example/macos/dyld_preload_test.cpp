// SPDX-License-Identifier: MIT
// Cross-process macOS DYLD_INSERT_LIBRARIES end-to-end test driver.
// Acts as the SHM controller, spawns an unmodified target binary with
// libbpftime-agent.dylib preloaded (directly and via `bpftime start`), and
// verifies fail-open cold start, process filtering, startup main-executable
// attach, kernel helpers (pid_tgid, ktime, current_comm), fork safety, late
// dlopen() attach (including relative paths), alive-PID cleanup, and SHM
// removal.
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "frida_register_def.hpp"
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace bpftime;

#if defined(__aarch64__)
constexpr int PARM1_OFFSET = offsetof(pt_regs, regs[0]);
constexpr int RETURN_OFFSET = offsetof(pt_regs, regs[0]);
#elif defined(__x86_64__)
constexpr int PARM1_OFFSET = offsetof(pt_regs, di);
constexpr int RETURN_OFFSET = offsetof(pt_regs, ax);
#else
#error "macos_dyld_preload_test supports arm64 and x86_64 only"
#endif

static void require(bool ok, const std::string &message)
{
	if (!ok)
		throw std::runtime_error(message);
}

static bool shm_residue_exists(const std::string &name)
{
#ifdef __APPLE__
	return std::filesystem::exists("/tmp/boost_interprocess/" + name);
#else
	return std::filesystem::exists("/dev/shm/" + name);
#endif
}

struct ChildResult {
	int exit_code = -1;
	std::string stdout_text;
	std::string stderr_text;
};

static std::string read_fd_all(int fd)
{
	std::string out;
	char buf[1024];
	for (;;) {
		ssize_t n = ::read(fd, buf, sizeof(buf));
		if (n > 0)
			out.append(buf, static_cast<size_t>(n));
		else
			break;
	}
	return out;
}

static ChildResult
run_child(const std::vector<std::string> &argv,
	  const std::vector<std::pair<std::string, std::string>> &env_overrides,
	  pid_t *child_pid_out = nullptr)
{
	int out_pipe[2]{ -1, -1 };
	int err_pipe[2]{ -1, -1 };
	require(::pipe(out_pipe) == 0 && ::pipe(err_pipe) == 0, "pipe failed");

	pid_t pid = ::fork();
	require(pid >= 0, "fork failed");
	if (pid == 0) {
		::dup2(out_pipe[1], STDOUT_FILENO);
		::dup2(err_pipe[1], STDERR_FILENO);
		::close(out_pipe[0]);
		::close(out_pipe[1]);
		::close(err_pipe[0]);
		::close(err_pipe[1]);
		for (const auto &[k, v] : env_overrides) {
			if (v.empty())
				::unsetenv(k.c_str());
			else
				::setenv(k.c_str(), v.c_str(), 1);
		}
		std::vector<char *> c_argv;
		c_argv.reserve(argv.size() + 1);
		for (const auto &s : argv)
			c_argv.push_back(const_cast<char *>(s.c_str()));
		c_argv.push_back(nullptr);
		::execv(argv[0].c_str(), c_argv.data());
		_exit(127);
	}

	if (child_pid_out)
		*child_pid_out = pid;
	::close(out_pipe[1]);
	::close(err_pipe[1]);

	ChildResult res;
	res.stdout_text = read_fd_all(out_pipe[0]);
	res.stderr_text = read_fd_all(err_pipe[0]);
	::close(out_pipe[0]);
	::close(err_pipe[0]);

	int status = 0;
	require(::waitpid(pid, &status, 0) == pid, "waitpid failed");
	require(WIFEXITED(status), "child terminated abnormally by signal");
	res.exit_code = WEXITSTATUS(status);
	return res;
}

struct ShmSession {
	std::string shm_name;
	bool owns_shm = false;
	int map_fd = -1, comm_map_fd = -1, uprobe_prog_fd = -1,
	    uret_prog_fd = -1, uprobe_event_fd = -1, uret_event_fd = -1,
	    uprobe_link_fd = -1, uret_link_fd = -1;

	void close()
	{
		for (int fd : { uret_link_fd, uprobe_link_fd, uret_event_fd,
			       uprobe_event_fd, uret_prog_fd, uprobe_prog_fd,
			       comm_map_fd, map_fd }) {
			if (fd >= 0) {
				bpftime_close(fd);
				::close(fd);
			}
		}
		uprobe_link_fd = uret_link_fd = uprobe_event_fd =
			uret_event_fd = uprobe_prog_fd = uret_prog_fd =
				comm_map_fd = map_fd = -1;
		if (owns_shm) {
			bpftime_destroy_global_shm();
			bpftime_remove_global_shm();
			owns_shm = false;
		}
	}
	~ShmSession() { close(); }
};

static ShmSession setup_shm_session(const std::string &shm_name, bool jit,
				    const std::string &module_path,
				    uint64_t symbol_offset)
{
	require(::setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) == 0,
		"setenv BPFTIME_GLOBAL_SHM_NAME failed");
	bpftime_remove_global_shm();
	bpftime_initialize_global_shm(shm_open_type::SHM_CREATE_ONLY);

	ShmSession s;
	s.shm_name = shm_name;
	s.owns_shm = true;

	runtime_config config{};
	config.set_vm_name("ubpf");
	config.jit_enabled = jit;
	config.enable_kernel_helper_group = true;
	config.enable_ufunc_helper_group = false;
	config.enable_shm_maps_helper_group = true;
	bpftime_set_runtime_config(runtime_config(config));

	// Slots: 0=calls, 1=arg_sum, 2=ret_sum, 3=pid_tgid, 4=ktime_ns.
	bpf_map_attr attr{};
	attr.type = static_cast<uint32_t>(bpf_map_type::BPF_MAP_TYPE_ARRAY);
	attr.key_size = sizeof(uint32_t);
	attr.value_size = sizeof(uint64_t);
	attr.max_ents = 5;
	s.map_fd = bpftime_maps_create(-1, "dyld_stats", attr);
	require(s.map_fd >= 0, "bpftime_maps_create failed");
	for (uint32_t k = 0; k < 5; ++k) {
		const uint64_t zero = 0;
		require(bpftime_map_update_elem(s.map_fd, &k, &zero, 0) == 0,
			"map zero init failed");
	}

	bpf_map_attr comm_attr{};
	comm_attr.type = static_cast<uint32_t>(bpf_map_type::BPF_MAP_TYPE_ARRAY);
	comm_attr.key_size = sizeof(uint32_t);
	comm_attr.value_size = 16;
	comm_attr.max_ents = 1;
	s.comm_map_fd = bpftime_maps_create(-1, "dyld_comm", comm_attr);
	require(s.comm_map_fd >= 0, "comm map creation failed");
	{
		const uint32_t k = 0;
		char zeros[16]{};
		require(bpftime_map_update_elem(s.comm_map_fd, &k, zeros, 0) ==
				0,
			"comm map zero init failed");
	}

	const ebpf_inst uprobe_insns[] = {
		{ EBPF_OP_MOV64_REG, 6, 1, 0, 0 }, // r6 = ctx
		{ EBPF_OP_LDXDW, 7, 6, PARM1_OFFSET, 0 }, // r7 = arg1
		// slot 0 += 1
		{ EBPF_OP_STW, 10, 0, -4, 0 },
		{ EBPF_OP_LDDW, 1, 1, 0, s.map_fd }, { 0, 0, 0, 0, 0 },
		{ EBPF_OP_MOV64_REG, 2, 10, 0, 0 },
		{ EBPF_OP_ADD64_IMM, 2, 0, 0, -4 },
		{ EBPF_OP_CALL, 0, 0, 0, 1 }, // bpf_map_lookup_elem
		{ EBPF_OP_JEQ_IMM, 0, 0, 3, 0 },
		{ EBPF_OP_LDXDW, 1, 0, 0, 0 },
		{ EBPF_OP_ADD64_IMM, 1, 0, 0, 1 },
		{ EBPF_OP_STXDW, 0, 1, 0, 0 },
		// slot 1 += arg1
		{ EBPF_OP_STW, 10, 0, -4, 1 },
		{ EBPF_OP_LDDW, 1, 1, 0, s.map_fd }, { 0, 0, 0, 0, 0 },
		{ EBPF_OP_MOV64_REG, 2, 10, 0, 0 },
		{ EBPF_OP_ADD64_IMM, 2, 0, 0, -4 },
		{ EBPF_OP_CALL, 0, 0, 0, 1 },
		{ EBPF_OP_JEQ_IMM, 0, 0, 3, 0 },
		{ EBPF_OP_LDXDW, 1, 0, 0, 0 },
		{ EBPF_OP_ADD64_REG, 1, 7, 0, 0 },
		{ EBPF_OP_STXDW, 0, 1, 0, 0 },
		// slot 3 = bpf_get_current_pid_tgid() (helper 14)
		{ EBPF_OP_CALL, 0, 0, 0, 14 },
		{ EBPF_OP_STXDW, 10, 0, -16, 0 },
		{ EBPF_OP_STW, 10, 0, -4, 3 },
		{ EBPF_OP_LDDW, 1, 1, 0, s.map_fd }, { 0, 0, 0, 0, 0 },
		{ EBPF_OP_MOV64_REG, 2, 10, 0, 0 },
		{ EBPF_OP_ADD64_IMM, 2, 0, 0, -4 },
		{ EBPF_OP_MOV64_REG, 3, 10, 0, 0 },
		{ EBPF_OP_ADD64_IMM, 3, 0, 0, -16 },
		{ EBPF_OP_MOV64_IMM, 4, 0, 0, 0 },
		{ EBPF_OP_CALL, 0, 0, 0, 2 }, // bpf_map_update_elem
		// slot 4 = bpf_ktime_get_ns() (helper 5)
		{ EBPF_OP_CALL, 0, 0, 0, 5 },
		{ EBPF_OP_STXDW, 10, 0, -16, 0 },
		{ EBPF_OP_STW, 10, 0, -4, 4 },
		{ EBPF_OP_LDDW, 1, 1, 0, s.map_fd }, { 0, 0, 0, 0, 0 },
		{ EBPF_OP_MOV64_REG, 2, 10, 0, 0 },
		{ EBPF_OP_ADD64_IMM, 2, 0, 0, -4 },
		{ EBPF_OP_MOV64_REG, 3, 10, 0, 0 },
		{ EBPF_OP_ADD64_IMM, 3, 0, 0, -16 },
		{ EBPF_OP_MOV64_IMM, 4, 0, 0, 0 },
		{ EBPF_OP_CALL, 0, 0, 0, 2 },
		// comm_map[0] = bpf_get_current_comm(&buf, 16) (helper 16)
		{ EBPF_OP_STXDW, 10, 1, -32, 0 }, // zero 16B stack buffer
		{ EBPF_OP_MOV64_IMM, 1, 0, 0, 0 },
		{ EBPF_OP_STXDW, 10, 1, -32, 0 },
		{ EBPF_OP_STXDW, 10, 1, -24, 0 },
		{ EBPF_OP_MOV64_REG, 1, 10, 0, 0 },
		{ EBPF_OP_ADD64_IMM, 1, 0, 0, -32 },
		{ EBPF_OP_MOV64_IMM, 2, 0, 0, 16 },
		{ EBPF_OP_CALL, 0, 0, 0, 16 }, // bpf_get_current_comm
		{ EBPF_OP_STW, 10, 0, -4, 0 },
		{ EBPF_OP_LDDW, 1, 1, 0, s.comm_map_fd }, { 0, 0, 0, 0, 0 },
		{ EBPF_OP_MOV64_REG, 2, 10, 0, 0 },
		{ EBPF_OP_ADD64_IMM, 2, 0, 0, -4 },
		{ EBPF_OP_MOV64_REG, 3, 10, 0, 0 },
		{ EBPF_OP_ADD64_IMM, 3, 0, 0, -32 },
		{ EBPF_OP_MOV64_IMM, 4, 0, 0, 0 },
		{ EBPF_OP_CALL, 0, 0, 0, 2 },
		{ EBPF_OP_MOV64_IMM, 0, 0, 0, 0 },
		{ EBPF_OP_EXIT, 0, 0, 0, 0 },
	};
	s.uprobe_prog_fd = bpftime_progs_create(
		-1, uprobe_insns, std::size(uprobe_insns), "dyld_on_entry",
		static_cast<int>(bpf_prog_type::BPF_PROG_TYPE_KPROBE));
	require(s.uprobe_prog_fd >= 0, "uprobe program creation failed");

	const ebpf_inst uretprobe_insns[] = {
		{ EBPF_OP_LDXDW, 7, 1, RETURN_OFFSET, 0 },
		{ EBPF_OP_STW, 10, 0, -4, 2 },
		{ EBPF_OP_LDDW, 1, 1, 0, s.map_fd }, { 0, 0, 0, 0, 0 },
		{ EBPF_OP_MOV64_REG, 2, 10, 0, 0 },
		{ EBPF_OP_ADD64_IMM, 2, 0, 0, -4 },
		{ EBPF_OP_CALL, 0, 0, 0, 1 },
		{ EBPF_OP_JEQ_IMM, 0, 0, 3, 0 },
		{ EBPF_OP_LDXDW, 1, 0, 0, 0 },
		{ EBPF_OP_ADD64_REG, 1, 7, 0, 0 },
		{ EBPF_OP_STXDW, 0, 1, 0, 0 },
		{ EBPF_OP_MOV64_IMM, 0, 0, 0, 0 },
		{ EBPF_OP_EXIT, 0, 0, 0, 0 },
	};
	s.uret_prog_fd = bpftime_progs_create(
		-1, uretprobe_insns, std::size(uretprobe_insns),
		"dyld_on_return",
		static_cast<int>(bpf_prog_type::BPF_PROG_TYPE_KPROBE));
	require(s.uret_prog_fd >= 0, "uretprobe program creation failed");

	s.uprobe_event_fd = bpftime_uprobe_create(
		-1, 0, module_path.c_str(), symbol_offset, false, 0);
	s.uret_event_fd = bpftime_uprobe_create(
		-1, 0, module_path.c_str(), symbol_offset, true, 0);
	require(s.uprobe_event_fd >= 0 && s.uret_event_fd >= 0,
		"bpftime_uprobe_create failed");

	bpf_link_create_args link_args{};
	link_args.prog_fd = s.uprobe_prog_fd;
	link_args.target_fd = s.uprobe_event_fd;
	link_args.attach_type = BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE;
	s.uprobe_link_fd = bpftime_link_create(-1, &link_args);
	link_args.prog_fd = s.uret_prog_fd;
	link_args.target_fd = s.uret_event_fd;
	s.uret_link_fd = bpftime_link_create(-1, &link_args);
	require(s.uprobe_link_fd >= 0 && s.uret_link_fd >= 0,
		"bpftime_link_create failed");
	return s;
}

static uint64_t read_slot(int map_fd, uint32_t key)
{
	const void *ptr = bpftime_map_lookup_elem(map_fd, &key);
	require(ptr != nullptr, "map lookup failed");
	uint64_t val = 0;
	std::memcpy(&val, ptr, sizeof(val));
	return val;
}

static std::string read_comm(int comm_map_fd)
{
	const uint32_t key = 0;
	const void *ptr = bpftime_map_lookup_elem(comm_map_fd, &key);
	require(ptr != nullptr, "comm map lookup failed");
	char buf[17]{};
	std::memcpy(buf, ptr, 16);
	return std::string(buf);
}

static uint64_t resolve_dylib_symbol_offset(const std::string &dylib_path,
					    const char *symbol)
{
	void *h = ::dlopen(dylib_path.c_str(), RTLD_LOCAL | RTLD_NOW);
	if (!h) {
		const char *err = dlerror();
		throw std::runtime_error(std::string("dlopen failed: ") +
					 (err ? err : "unknown"));
	}
	void *sym = ::dlsym(h, symbol);
	if (!sym) {
		const char *err = dlerror();
		::dlclose(h);
		throw std::runtime_error(std::string("dlsym failed: ") +
					 (err ? err : "unknown"));
	}
	Dl_info info{};
	if (::dladdr(sym, &info) == 0 || info.dli_fbase == nullptr) {
		::dlclose(h);
		throw std::runtime_error("dladdr failed");
	}
	const uint64_t offset = reinterpret_cast<uintptr_t>(sym) -
				reinterpret_cast<uintptr_t>(info.dli_fbase);
	::dlclose(h);
	return offset;
}

static std::string unique_shm_name(const char *tag)
{
	return std::string("bpftime-dyld-test-") + tag + "-" +
	       std::to_string(::getpid()) + "-" +
	       std::to_string(std::chrono::steady_clock::now()
				      .time_since_epoch()
				      .count());
}

static void assert_session_metrics(const ShmSession &s, pid_t expected_pid,
				   uint32_t iterations)
{
	const uint64_t expected_arg_sum =
		static_cast<uint64_t>(iterations) * (iterations + 1) / 2;
	const uint64_t expected_ret_sum =
		expected_arg_sum * 10 + iterations * 3;
	const uint64_t actual_calls = read_slot(s.map_fd, 0);
	require(actual_calls == iterations,
		"call count mismatch: actual=" + std::to_string(actual_calls) +
			" expected=" + std::to_string(iterations));
	require(read_slot(s.map_fd, 1) == expected_arg_sum,
		"arg_sum mismatch");
	require(read_slot(s.map_fd, 2) == expected_ret_sum,
		"ret_sum mismatch");
	const uint64_t pid_tgid = read_slot(s.map_fd, 3);
	require(static_cast<pid_t>(pid_tgid >> 32) == expected_pid,
		"bpf_get_current_pid_tgid mismatch");
	require(read_slot(s.map_fd, 4) > 0, "bpf_ktime_get_ns returned 0");
	require(read_comm(s.comm_map_fd) == "macos_dyld_targ",
		"bpf_get_current_comm mismatch: " + read_comm(s.comm_map_fd));

	size_t remaining_pids = 0;
	require(shm_holder.global_shared_memory
			.iterate_all_pids_in_alive_agent_set(
				[&](int) { ++remaining_pids; }),
		"iterate_all_pids_in_alive_agent_set failed");
	require(remaining_pids == 0, "alive agent pid leaked after child exit");
}

int main(int argc, char **argv)
{
	try {
		require(argc >= 5,
			"usage: macos_dyld_preload_test <agent_dylib> <target_bin> <target_dylib> <bpftime_cli>");
		const std::string agent_dylib = argv[1];
		const std::string target_bin = argv[2];
		const std::string target_dylib = argv[3];
		const std::string bpftime_cli = argv[4];
		spdlog::set_level(spdlog::level::err);

		const uint64_t dylib_offset = resolve_dylib_symbol_offset(
			target_dylib, "bpftime_macos_demo_compute");
		auto off_res = run_child({ target_bin, "offset" }, {});
		require(off_res.exit_code == 0, "failed to resolve local offset");
		const uint64_t local_offset = std::stoull(off_res.stdout_text);

		// 1. Cold fail-open without SHM: target succeeds and emits zero
		// unexpected stdout/stderr noise.
		{
			const std::string missing_shm =
				unique_shm_name("missing");
			auto r = run_child(
				{ target_bin, "local", "5" },
				{ { "DYLD_INSERT_LIBRARIES", agent_dylib },
				  { "BPFTIME_GLOBAL_SHM_NAME", missing_shm },
				  { "BPFTIME_LOG_OUTPUT", "" },
				  { "BPFTIME_USED", "" } });
			require(r.exit_code == 0,
				"cold fail-open exited non-zero");
			require(r.stdout_text == "TARGET_OK used=0\n",
				"cold fail-open stdout mismatch: " +
					r.stdout_text);
			require(r.stderr_text.empty(),
				"cold fail-open emitted stderr: " +
					r.stderr_text);
			require(!shm_residue_exists(missing_shm),
				"cold fail-open created SHM residue");
		}

		// 2. Process admission filter (DENY / ALLOW) skips before SHM/attach.
		{
			const std::string shm_name = unique_shm_name("filter");
			auto s = setup_shm_session(shm_name, true, target_dylib,
						   dylib_offset);
			auto r_deny = run_child(
				{ target_bin, "dlopen", target_dylib, "10" },
				{ { "DYLD_INSERT_LIBRARIES", agent_dylib },
				  { "BPFTIME_GLOBAL_SHM_NAME", shm_name },
				  { "BPFTIME_AGENT_DENY_PROCESS",
				    "macos_dyld_target" },
				  { "BPFTIME_AGENT_ALLOW_PROCESS", "" },
				  { "BPFTIME_USED", "" } });
			require(r_deny.exit_code == 0 &&
					r_deny.stdout_text ==
						"TARGET_OK used=0\n",
				"DENY filter did not skip target");
			require(read_slot(s.map_fd, 0) == 0,
				"DENY filter still fired probes");

			auto r_allow = run_child(
				{ target_bin, "dlopen", target_dylib, "10" },
				{ { "DYLD_INSERT_LIBRARIES", agent_dylib },
				  { "BPFTIME_GLOBAL_SHM_NAME", shm_name },
				  { "BPFTIME_AGENT_DENY_PROCESS", "" },
				  { "BPFTIME_AGENT_ALLOW_PROCESS",
				    "unrelated_proc" },
				  { "BPFTIME_USED", "" } });
			require(r_allow.exit_code == 0 &&
					r_allow.stdout_text ==
						"TARGET_OK used=0\n",
				"ALLOW filter did not skip target");
			require(read_slot(s.map_fd, 0) == 0,
				"ALLOW filter still fired probes");
			s.close();
			require(!shm_residue_exists(shm_name),
				"filter test leaked SHM");
		}

		// 3. Startup main-executable attach (module_name = "") + fork()
		// safety (child exits cleanly without corrupting parent or
		// double-counting? Actually child inherits hooked text and
		// executes 5 calls before exiting, wait—test `local` exact count
		// and `fork` survival separately).
		{
			const uint32_t iterations = 30;
			const std::string shm_name = unique_shm_name("local");
			auto s = setup_shm_session(shm_name, true, "",
						   local_offset);
			pid_t child_pid = -1;
			auto r = run_child(
				{ target_bin, "local",
				  std::to_string(iterations) },
				{ { "DYLD_INSERT_LIBRARIES", agent_dylib },
				  { "BPFTIME_GLOBAL_SHM_NAME", shm_name },
				  { "BPFTIME_AGENT_ALLOW_PROCESS", "" },
				  { "BPFTIME_AGENT_DENY_PROCESS", "" },
				  { "BPFTIME_USED", "" } },
				&child_pid);
			require(r.exit_code == 0,
				"local target exited non-zero: " +
					r.stderr_text);
			require(r.stdout_text == "TARGET_OK used=1\n",
				"local target BPFTIME_USED mismatch");
			assert_session_metrics(s, child_pid, iterations);
			s.close();
			require(!shm_residue_exists(shm_name),
				"local test leaked SHM");
		}

		// 4. fork() inside injected process stays crash-free and keeps
		// parent alive_agent_set cleanup accurate.
		{
			const uint32_t iterations = 15;
			const std::string shm_name = unique_shm_name("fork");
			auto s = setup_shm_session(shm_name, true, "",
						   local_offset);
			auto r = run_child(
				{ target_bin, "fork",
				  std::to_string(iterations) },
				{ { "DYLD_INSERT_LIBRARIES", agent_dylib },
				  { "BPFTIME_GLOBAL_SHM_NAME", shm_name },
				  { "BPFTIME_AGENT_ALLOW_PROCESS", "" },
				  { "BPFTIME_AGENT_DENY_PROCESS", "" },
				  { "BPFTIME_USED", "" } });
			require(r.exit_code == 0 &&
					r.stdout_text == "TARGET_OK used=1\n",
				"fork target failed: " + r.stderr_text);
			// Parent runs `iterations` calls; forked child runs 5.
			require(read_slot(s.map_fd, 0) >= iterations,
				"fork parent calls missing");
			size_t remaining_pids = 0;
			require(shm_holder.global_shared_memory
					.iterate_all_pids_in_alive_agent_set(
						[&](int) { ++remaining_pids; }),
				"iterate_all_pids_in_alive_agent_set failed");
			require(remaining_pids == 0,
				"fork test leaked alive agent pid");
			s.close();
			require(!shm_residue_exists(shm_name),
				"fork test leaked SHM");
		}

		// 5. Late dlopen() uprobe + uretprobe + kernel helpers under
		// interpreter and JIT modes (including relative dylib path).
		const std::string rel_dylib =
			std::filesystem::relative(target_dylib).string();
		for (bool jit : { false, true }) {
			const uint32_t iterations = 40;
			const std::string shm_name =
				unique_shm_name(jit ? "jit" : "interp");
			auto s = setup_shm_session(shm_name, jit, rel_dylib,
						   dylib_offset);
			pid_t child_pid = -1;
			auto r = run_child(
				{ target_bin, "dlopen", rel_dylib,
				  std::to_string(iterations) },
				{ { "DYLD_INSERT_LIBRARIES", agent_dylib },
				  { "BPFTIME_GLOBAL_SHM_NAME", shm_name },
				  { "BPFTIME_AGENT_ALLOW_PROCESS", "" },
				  { "BPFTIME_AGENT_DENY_PROCESS", "" },
				  { "BPFTIME_USED", "" } },
				&child_pid);
			require(r.exit_code == 0,
				"dlopen target exited non-zero: " +
					r.stderr_text);
			require(r.stdout_text == "TARGET_OK used=1\n",
				"agent did not mark BPFTIME_USED=1: " +
					r.stdout_text);
			assert_session_metrics(s, child_pid, iterations);
			s.close();
			require(!shm_residue_exists(shm_name),
				"dlopen test leaked SHM");
		}

		// 6. `bpftime start` CLI wrapper sets DYLD_INSERT_LIBRARIES and
		// executes target binary cleanly.
		{
			const uint32_t iterations = 25;
			const std::string shm_name = unique_shm_name("cli");
			auto s = setup_shm_session(shm_name, true, target_dylib,
						   dylib_offset);
			auto r = run_child(
				{ bpftime_cli, "start", target_bin, "dlopen",
				  target_dylib, std::to_string(iterations) },
				{ { "BPFTIME_GLOBAL_SHM_NAME", shm_name },
				  { "BPFTIME_AGENT_ALLOW_PROCESS", "" },
				  { "BPFTIME_AGENT_DENY_PROCESS", "" },
				  { "BPFTIME_USED", "" } });
			require(r.exit_code == 0,
				"bpftime start exited non-zero: " +
					r.stderr_text);
			require(r.stdout_text == "TARGET_OK used=1\n",
				"bpftime start target stdout mismatch: " +
					r.stdout_text);
			require(read_slot(s.map_fd, 0) == iterations,
				"bpftime start call count mismatch");
			s.close();
			require(!shm_residue_exists(shm_name),
				"cli test leaked SHM");
		}

		std::cout << "macos_dyld_preload_test: PASSED "
			     "(fail-open, filter, local, fork, interp/jit dlopen, helpers, cli start, cleanup)\n";
		return 0;
	} catch (const std::exception &ex) {
		std::cerr << "FAILED: " << ex.what() << "\n";
		return 1;
	}
}
