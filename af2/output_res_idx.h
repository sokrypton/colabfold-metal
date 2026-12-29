// Pure host helpers for AF2 output residue numbering (matching colabfold-cuda af2/src/af2.cu).
#pragma once

#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

namespace af2_output {

// Resolve 0-based output residue indices: honor output_residue_index when present
// with matching length, else fall back to model residue_index.
inline std::vector<int> resolveOutputResidueIndex(const int* outputResidueIndex, size_t outputLen,
                                                  const std::vector<int>& modelRi) {
  if (outputResidueIndex && outputLen == modelRi.size())
    return std::vector<int>(outputResidueIndex, outputResidueIndex + outputLen);
  return modelRi;
}

// Format a 1-based PDB residue sequence field (columns 23-30, 8 chars total) matching
// colabfold-cuda af2/src/af2.cu: 4-column resSeq for [-999, 9999], 5-column (absorbing
// the insertion-code column) for [-9999, 99999] or wrapped modulo 100000 so X stays at col 31.
inline std::string formatPdbResField(int resIdx0) {
  long long seq = (long long)resIdx0 + 1;
  if (seq < -9999 || seq > 99999) seq = ((seq % 100000) + 100000) % 100000;
  char res[16];
  snprintf(res, sizeof res, seq >= -999 && seq <= 9999 ? "%4d    " : "%5d   ", (int)seq);
  return std::string(res);
}

// Format the JSON array body for "token_res_ids" (1-based integers from 0-based output indices).
inline std::string formatTokenResIds(const std::vector<int>& outRi) {
  std::string out;
  out.reserve(outRi.size() * 6);
  for (size_t i = 0; i < outRi.size(); ++i) {
    if (i) out += ", ";
    out += std::to_string((long long)outRi[i] + 1);
  }
  return out;
}

}  // namespace af2_output
