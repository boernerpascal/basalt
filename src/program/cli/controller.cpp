#include "controller.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::program::cli {

/// `basalt controller [--python PY] [controller args...]`: the local control panel (serve/controller.py), a page on
/// this PC only that configures a model pack, saves it as a profile and starts and stops `basalt serve`. It runs
/// like `serve`: the Python side takes this process's place, from the directory above bin/. Only returns on failure.
int controller_subcommand(int argc, char** argv) {
    std::string python;
    std::vector<std::string> extra;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--python") {
            if (i + 1 >= argc) { basalt::log::error("basalt controller", "%s needs a value", a.c_str()); std::exit(2); }
            python = argv[++i];
        } else {
            extra.push_back(a);
        }
    }
    const std::string src_dir = basalt::platform::install_root();
    if (src_dir.empty()) { basalt::log::error("basalt controller", "cannot find the directory above this binary"); return 1; }
    if (python.empty()) python = basalt::platform::python_interpreter(src_dir);
    if (basalt::platform::set_working_dir(src_dir) != 0) {
        basalt::log::error("basalt controller", "cannot enter %s", src_dir.c_str());
        return 1;
    }
    std::vector<std::string> args = {python, "-m", "serve.controller"};
    args.insert(args.end(), extra.begin(), extra.end());
    // Does not return when it works. Windows has no exec, so this process waits for the controller and ends with
    // its exit code. Reaching the line below means the controller never started, and errno says why.
    basalt::platform::exec_replacing(args);
    basalt::log::error("basalt controller", "cannot run %s: %s", python.c_str(), std::strerror(errno));
    return 1;
}

}  // namespace basalt::program::cli