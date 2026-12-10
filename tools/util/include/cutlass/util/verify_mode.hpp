/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

/*! \file
    \brief The --verify option shared by the examples and the benchmarks.

    --verify=0 | none     no verification
    --verify=1 | device   device reference (default)
    --verify=2 | host     host reference
*/

#pragma once

#include <iostream>
#include <string>

#include "cutlass/util/command_line.h"

namespace cutlass {

/// Verification mode. The numbers are the documented --verify values.
enum class VerifyMode : int {
  None   = 0,
  Device = 1,
  Host   = 2
};

/// Reads --verify=<0|none|1|device|2|host> into `mode` (`default_mode` if absent or bare).
/// Returns false and prints an error for any other value.
inline bool parse_verify_mode(CommandLine const& cmd, VerifyMode& mode,
                              VerifyMode default_mode = VerifyMode::Device) {
  mode = default_mode;
  if (!cmd.check_cmd_line_flag("verify")) {
    return true;
  }
  std::string value;
  cmd.get_cmd_line_argument("verify", value);
  if (value.empty()) {
    return true;  // bare --verify keeps the default
  }
  if (value == "0" || value == "none") {
    mode = VerifyMode::None;
  } else if (value == "1" || value == "device") {
    mode = VerifyMode::Device;
  } else if (value == "2" || value == "host") {
    mode = VerifyMode::Host;
  } else {
    std::cerr << "Invalid --verify=" << value << ": use 0|none, 1|device or 2|host" << std::endl;
    return false;
  }
  return true;
}

} // namespace cutlass
