// Host ASan/UBSan test for AF2 output_residue_index resolution and PDB/JSON numbering.
#include "output_res_idx.h"
#include <cassert>
#include <climits>
#include <cstdio>
#include <string>
#include <vector>

static std::string makeAtomLine(char chain, int resIdx0) {
  char line[128];
  const std::string resField = af2_output::formatPdbResField(resIdx0);
  const int n = snprintf(line, sizeof line,
                         "ATOM  %5d %-4s %3s %c%s%8.3f%8.3f%8.3f%6.2f%6.2f           %c\n",
                         1, " CA ", "ALA", chain, resField.c_str(), 1.234, 5.678, 9.012, 1.0, 95.5, 'C');
  assert(n > 0 && (size_t)n < sizeof line);
  return std::string(line, (size_t)n);
}

int main() {
  // 1. Absent output_residue_index falls back cleanly to model residue_index.
  {
    const std::vector<int> modelRi = {0, 1, 2, 0, 1};
    const std::vector<int> outRi = af2_output::resolveOutputResidueIndex(nullptr, 0, modelRi);
    assert(outRi == modelRi);
    assert(af2_output::formatTokenResIds(outRi) == "1, 2, 3, 1, 2");
  }

  // 2. Present output_residue_index with custom offset, gapped, negative, and multichain numbering.
  {
    // Two chains: model residue_index resets per chain, while authored residueNumbering has
    // a positive offset + gap on chain A (50, 51, 55) and negative/zero numbering on chain B (-5, -1, 0, 1).
    const std::vector<int> modelRi = {0, 1, 2, 0, 1, 2, 3};
    const std::vector<int> custom = {49, 50, 54, -6, -2, -1, 0};
    const std::vector<int> outRi = af2_output::resolveOutputResidueIndex(custom.data(), custom.size(), modelRi);
    assert(outRi == custom);
    assert(modelRi == (std::vector<int>{0, 1, 2, 0, 1, 2, 3}));
    assert(af2_output::formatTokenResIds(outRi) == "50, 51, 55, -5, -1, 0, 1");

    // Verify PDB column layout: cols 23-30 (0-based [22..29]) are resField, col 31 (0-based 30) starts X.
    const std::string lineA = makeAtomLine('A', outRi[2]);
    assert(lineA.substr(22, 8) == "  55    ");
    assert(lineA.substr(30, 8) == "   1.234");

    const std::string lineB0 = makeAtomLine('B', outRi[3]);
    assert(lineB0.substr(22, 8) == "  -5    ");
    assert(lineB0.substr(30, 8) == "   1.234");

    const std::string lineB2 = makeAtomLine('B', outRi[5]);
    assert(lineB2.substr(22, 8) == "   0    ");
    assert(lineB2.substr(30, 8) == "   1.234");
  }

  // 3. PDB resSeq boundary values: 4-col [-999, 9999], 5-col [-9999, 99999], and modulo wrap.
  {
    struct Case { int resIdx0; const char* expected; };
    const Case cases[] = {
      {0, "   1    "},
      {-1000, "-999    "},
      {-1001, "-1000   "},
      {-10000, "-9999   "},
      {-10001, "90000   "},
      {9998, "9999    "},
      {9999, "10000   "},
      {99998, "99999   "},
      {99999, "   0    "},
      {100004, "   5    "},
      {INT_MAX, "83648   "},  // (2147483648 % 100000) == 83648
      {INT_MIN, "16353   "},  // ((-2147483647 % 100000) + 100000) % 100000 == 16353
    };
    for (const Case& c : cases) {
      const std::string got = af2_output::formatPdbResField(c.resIdx0);
      assert(got.size() == 8);
      assert(got == c.expected);
      const std::string atom = makeAtomLine('A', c.resIdx0);
      assert(atom.substr(30, 8) == "   1.234");
    }
    assert(af2_output::formatTokenResIds({INT_MAX, INT_MIN}) == "2147483648, -2147483647");
  }

  // 4. Mismatched length falls back safely to modelRi without OOB reads; empty sequence works.
  {
    const std::vector<int> modelRi = {0, 1, 2};
    const int shortBuf[2] = {10, 11};
    const int longBuf[4] = {10, 11, 12, 13};
    assert(af2_output::resolveOutputResidueIndex(shortBuf, 2, modelRi) == modelRi);
    assert(af2_output::resolveOutputResidueIndex(longBuf, 4, modelRi) == modelRi);

    const std::vector<int> empty;
    assert(af2_output::resolveOutputResidueIndex(nullptr, 0, empty).empty());
    assert(af2_output::formatTokenResIds(empty).empty());
  }

  printf("af2_output_res_idx_test: PASS\n");
  return 0;
}
