// The fold's files and its ranking score's structure terms (output.mm).
#pragma once
#include "af3.h"
#include <string>
#include <vector>

struct Scores { bool clash; double disordered; };
void setOutputInput(const std::string& dir);           // the featurised input the files are written against
// the structure (.pdb, or mmCIF for a .cif path), per-atom pLDDT as B-factors; the dense slot of each atom written
std::vector<size_t> writeStructure(const std::string& path, const std::vector<float>& x, const float* bfactors);
void writeConfidenceFiles(const std::string& path, const std::vector<size_t>& order, int n, int dense, const ConfidenceOut& c,
                          const std::vector<float>& contact, double ranking, const Scores& s);
// samples: the samples a seed draws together - RoseTTAFold3's clash test divides by it (scores.cuh, hasClashChainPairs)
Scores structureScores(const std::vector<float>& x, int samples);
double rankingScore(double ptm, double iptm, const Scores& s);
// the family's ipTM: protenix's (protenix2, mol1), chai-1's and RoseTTAFold3's are 0 for one chain where AF3's is
// undefined (scores.cuh)
double familyIptm(double iptm);
int scorePdbMain(const std::string& path);
