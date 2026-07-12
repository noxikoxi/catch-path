#ifndef CONFIG_H
#define CONFIG_H

#include <string>
#include "types.h"

namespace config {
    inline bool verbose = true;
    inline bool debug = false;

    inline unsigned int transposition_table_size = 1024; // in MB
    constexpr U32 MAX_NODES = 15000000;

    inline std::string author = "Tomasz Cach";
    inline std::string name = "CatchPath v1.0";
}

#endif // CONFIG_H
