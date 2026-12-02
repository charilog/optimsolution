#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <cctype>

#include "options.h"

namespace optimsolution {

struct SensitivityOptions {
    bool enabled = false;
    std::string mode = "grid";         // "grid" or "one-at-a-time"
    std::string output_csv = "sensitivity_results.csv";
    std::vector<std::string> params;   // order of parameters (e.g., {"F","CR"})
    // grid of values per parameter (key is method-specific option name, value list is doubles)
    std::unordered_map<std::string, std::vector<double>> values;
};


struct Config {
    GeneralOptions     g;
    TerminationOptions t;
    MethodConfig       methodKV;
    InitOptions        init;
    SensitivityOptions sens;    

    static Config load(const std::string& path, const std::string& methodName);
};

// Effective end-of-run refinement for the method a Config was loaded for:
// the [global] end_local_refine / end_local_method defaults, overridden by
// the method's own section when it sets them. "none"/"off"/"0"/empty as the
// method disables it. Every run mode passes this to
// Optimizer::setEndLocalFromGlobal(), so a method section's own setting is
// honored the same way everywhere (and the generic refinement in
// Optimizer::run() never runs against the method section's wish).
inline void effectiveEndLocal(const Config& c, bool& enable, std::string& method)
{
    enable = c.g.end_local_refine;
    method = c.g.end_local_method;
    enable = c.methodKV.getBool("end_local_refine", enable);
    method = c.methodKV.getStr("end_local_method", method);
    for (auto& ch : method) ch = (char)std::tolower((unsigned char)ch);
    if (method.empty() || method == "none" || method == "off" || method == "0") enable = false;
}

} // namespace optimsolution
