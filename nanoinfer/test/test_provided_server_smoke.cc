// End-to-end smoke on tiny: spawn nanoinferd_ref, make one non-streaming and
// one streaming request, check the response shape and the SSE frame sequence.
// tiny has random weights, so only the protocol is checked, not the content.
#include <gtest/gtest.h>

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <string>

#include "httplib.h"
#include "nlohmann/json.hpp"

/// macOS <unistd.h> does not always expose the global environ in strict C++23
/// mode (it is a crt-provided, C-convention implicit declaration); declare it
/// explicitly for posix_spawn.
extern char** environ;

namespace {

/// Spawns nanoinferd_ref and returns its pid; the actual listening port is
/// read back from its stdout. --port 0 lets the kernel pick, so concurrent
/// test runs do not collide on a fixed port.
pid_t spawn_server(int& port) {
  int pipe_fd[2];
  if (pipe(pipe_fd) != 0) return -1;

  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, pipe_fd[1], STDOUT_FILENO);
  posix_spawn_file_actions_addclose(&actions, pipe_fd[0]);

  const char* exe = NANOINFERD_EXE;
  char* argv[] = {const_cast<char*>(exe),
                  const_cast<char*>("--model"), const_cast<char*>("tiny:20260832"),
                  const_cast<char*>("--port"),  const_cast<char*>("0"),
                  const_cast<char*>("--max-tokens"), const_cast<char*>("16"),
                  nullptr};
  pid_t pid = -1;
  const int rc = posix_spawn(&pid, exe, &actions, nullptr, argv, environ);
  posix_spawn_file_actions_destroy(&actions);
  close(pipe_fd[1]);
  if (rc != 0) { close(pipe_fd[0]); return -1; }

  std::string line;
  char c = 0;
  while (read(pipe_fd[0], &c, 1) == 1 && c != '\n') line += c;
  close(pipe_fd[0]);
  const size_t colon = line.rfind(':');
  port = colon == std::string::npos ? 0 : std::atoi(line.c_str() + colon + 1);
  return pid;
}

}  // namespace

TEST(Provided, ServerAnswersNonStreamingAndStreaming) {
  int port = 0;
  const pid_t pid = spawn_server(port);
  // SIGTERM + waitpid in a destructor: an early ASSERT return, a json parse
  // exception, and normal exit all reap the child, so nanoinferd never leaks
  // as a zombie holding the port.
  struct ServerGuard {
    pid_t pid;
    ~ServerGuard() {
      if (pid > 0) { kill(pid, SIGTERM); int st = 0; waitpid(pid, &st, 0); }
    }
  } guard{pid};
  ASSERT_GT(pid, 0) << "failed to spawn nanoinferd_ref";
  ASSERT_GT(port, 0) << "no port read from stdout";

  httplib::Client cli("127.0.0.1", port);
  cli.set_read_timeout(60, 0);

  // non-streaming
  const auto res = cli.Post(
      "/v1/chat/completions", R"({"model":"tiny","messages":[{"role":"user","content":"hi"}]})",
      "application/json");
  ASSERT_TRUE(res) << "non-streaming request failed";
  EXPECT_EQ(res->status, 200);
  const auto j = nlohmann::json::parse(res->body);
  EXPECT_EQ(j["object"], "chat.completion");
  EXPECT_TRUE(j["choices"][0]["message"].contains("content"));
  EXPECT_TRUE(j["usage"].contains("total_tokens"));

  // streaming
  std::string sse;
  const auto res2 = cli.Post(
      "/v1/chat/completions", httplib::Headers{},
      R"({"model":"tiny","messages":[{"role":"user","content":"hi"}],)"
      R"("stream":true,"stream_options":{"include_usage":true}})",
      "application/json",
      [&](const char* data, size_t len) { sse.append(data, len); return true; });
  ASSERT_TRUE(res2) << "streaming request failed";
  EXPECT_TRUE(sse.starts_with("data: "));
  EXPECT_NE(sse.find("chat.completion.chunk"), std::string::npos);
  EXPECT_NE(sse.find("\"usage\""), std::string::npos);
  EXPECT_TRUE(sse.ends_with("data: [DONE]\n\n"));
}
