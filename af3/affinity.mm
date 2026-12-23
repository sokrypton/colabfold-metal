// Boltz-2's affinity head on Metal (boltz/model/modules/affinity.py, AffinityModule + AffinityHeadsTransformer;
// boltz2.py's ensemble of affinity_module1 and affinity_module2; cuda/af3/src/affinity.cuh is the reading).
//
// Each ensemble, on the trunk pair z (float32) and the affinity pass's s_inputs:
//   z  = z_linear(z_norm(z * cross))  +  s_to_z_prod_in1(s)[i]  +  s_to_z_prod_in2(s)[j]
//   z += conditioner(cat[z, embed(distogram of the representative atoms)])   (LN 2C, 2C -> C, two transitions)
//   z  = pair-only pairformer(z, mask = cross)                               (the trunk's own pair updates)
//   g  = masked mean of z over cross without its diagonal -> out_mlp -> pred_value, pred_score -> logits_binary
// cross is binder x receptor + receptor x binder + binder x binder: the binder is Boltz's affinity_token_mask,
// the receptor its mol_type == 0 (protein) tokens. The two ensembles' pred_value and sigmoid(logits) are averaged.
#include "af3.h"
#include <cmath>

namespace {
void linF32(const float* X, const std::string& w, float* Y, size_t rows, int in, int out) {
  if (lenW(w) != (size_t)in * out) die("%s has %zu elements, not %d x %d", w.c_str(), lenW(w), in, out);
  gemm(X, W(w), Y, rows, in, out);
}

void affinityRequire(const std::string& P) {
  auto need = [](const std::string& k) { if (!hasW(k)) die("affinity: missing weight %s", k.c_str()); };
  for (auto n : {"boundaries", "distBinEmbed", "sToZIn1", "sToZIn2", "zLinear", "zNormScale", "zNormOffset",
                 "condNormScale", "condNormOffset", "condProj", "outMlp0", "outMlp0Bias", "outMlp1", "outMlp1Bias",
                 "logitsBinary", "logitsBinaryBias"}) need(P + "." + n);
  for (int k = 0; k < 3; ++k)
    for (auto h : {".predValue", ".predScore"}) { need(P + h + num(k)); need(P + h + num(k) + "Bias"); }
  for (int t = 0; t < 2; ++t)
    for (auto s : {".inputLayerNormScale", ".inputLayerNormOffset", ".transition1", ".transition2"})
      need(P + ".cond" + num(t) + s);
  const int nb = metaI(P + ".blocks");
  for (int i = 0; i < nb; ++i) {
    const std::string q = P + ".pf." + num(i);
    for (auto d : {".triangleMultiplicationOutgoing", ".triangleMultiplicationIncoming"})
      for (auto s : {".leftNormInputScale", ".leftNormInputOffset", ".projection", ".gate", ".centerNormScale",
                     ".centerNormOffset", ".outputProjection", ".gatingLinear"}) need(q + d + s);
    for (auto a : {".pairAttention1", ".pairAttention2"})
      if (!M.has(q + a + ".heads")) die("affinity: missing %s%s.heads", q.c_str(), a);
    for (auto s : {".inputLayerNormScale", ".inputLayerNormOffset", ".transition1", ".transition2"})
      need(q + ".pairTransition" + s);
  }
}

AffinityOut affinityModule(const float* trunkPair, const float* sInputs, const float* rep, const float* binder,
                           const float* receptor, int n, const std::string& P, const AffinityTap& tap) {
  const int C = metaI(P + ".pairChannels"), Cs = metaI(P + ".singleChannels"), nb = metaI(P + ".blocks");
  const size_t pairs = (size_t)n * n;
  auto show = [&](const char* name, const float* d, size_t len) { if (tap) tap(P + "." + name, d, len); };

  float* mask = scratch<float>("aff.mask", pairs);
  run1d("af3_affinity_mask", pairs, AffinityMaskArgs{binder, receptor, mask, (uint)n, 1u});

  float* base = scratch<float>("aff.base", pairs * C);
  run1d("af3_affinity_select", pairs * C, AffinitySelectArgs{trunkPair, mask, base, pairs, (uint)C, 0});
  float* zn = scratch<float>("aff.zn", pairs * C);
  ln(base, zn, pairs, C, P + ".zNormScale", P + ".zNormOffset");
  float* z = scratch<float>("aff.zl", pairs * C);
  linF32(zn, P + ".zLinear", z, pairs, C, C);
  float* proj = scratch<float>("aff.proj", 2 * (size_t)n * C);
  float *row = proj, *col = proj + (size_t)n * C;
  linF32(sInputs, P + ".sToZIn1", row, n, Cs, C);
  linF32(sInputs, P + ".sToZIn2", col, n, Cs, C);
  run1d("af3_affinity_broadcast", pairs * C, AffinityBroadcastArgs{z, row, col, (uint)n, (uint)C});
  show("zIn", z, pairs * C);

  const int ne = (int)lenW(P + ".boundaries");
  if (lenW(P + ".distBinEmbed") != (size_t)(ne + 1) * C)
    die("%s: %d bin edges against a %zu-row embedding", P.c_str(), ne, lenW(P + ".distBinEmbed") / C);
  int* bins = scratch<int>("aff.bins", pairs);
  run1d("af3_affinity_bin", pairs, AffinityBinArgs{rep, W(P + ".boundaries"), bins, (uint)n, (uint)ne});
  float* embed = scratch<float>("aff.embed", pairs * C);
  run1d("af3_affinity_embed", pairs * C, AffinityEmbedArgs{bins, W(P + ".distBinEmbed"), embed, pairs, (uint)C, 0});
  float* cat = scratch<float>("aff.cat", pairs * 2 * C);
  run1d("af3_affinity_concat", pairs * 2 * C, AffinityConcatArgs{z, embed, cat, pairs, (uint)C, 0});
  float* lnOut = scratch<float>("aff.ln", pairs * 2 * C);
  ln(cat, lnOut, pairs, 2 * C, P + ".condNormScale", P + ".condNormOffset");
  float* cond = scratch<float>("aff.cond", pairs * C);
  linF32(lnOut, P + ".condProj", cond, pairs, 2 * C, C);
  takePairLn(cond, "");
  transition(cond, pairs, C, P + ".cond0", P + ".cond1.inputLayerNorm");
  transition(cond, pairs, C, P + ".cond1");
  add(z, cond, pairs * C);
  show("zCond", z, pairs * C);
  releaseScratch({"aff.base", "aff.zn", "aff.proj", "aff.embed", "aff.cat", "aff.ln", "aff.cond", "aff.bins"});

  takePairLn(z, "");
  const Masks crossMask{mask, nullptr, false};
  for (int k = 0; k < nb; ++k)
    pairUpdates(z, crossMask, n, C, P + ".pf." + num(k),
                k + 1 < nb ? P + ".pf." + num(k + 1) + ".triangleMultiplicationOutgoing.leftNormInput" : "");
  show("zStack", z, pairs * C);

  float* readMask = scratch<float>("aff.readMask", pairs);
  run1d("af3_affinity_mask", pairs, AffinityMaskArgs{binder, receptor, readMask, (uint)n, 0u});
  const int S = (int)(lenW(P + ".outMlp1") / C);
  float* g = scratch<float>("aff.g", 2 * (size_t)C + 3 * (size_t)S + 2);
  float *g2 = g + C, *h = g2 + C, *a = h + S, *b = a + S, *o = b + S;
  run1d("af3_affinity_mean", C, AffinityMeanArgs{z, readMask, g, (uint)n, (uint)C});
  show("g", g, C);
  linF32(g, P + ".outMlp0", g2, 1, C, C);
  run1d("af3_affinity_bias", C, AffinityBiasArgs{g2, W(P + ".outMlp0Bias"), (uint)C, 1u});
  linF32(g2, P + ".outMlp1", h, 1, C, S);
  run1d("af3_affinity_bias", S, AffinityBiasArgs{h, W(P + ".outMlp1Bias"), (uint)S, 1u});
  for (int w = 0; w < 2; ++w) {
    const std::string pre = P + (w == 0 ? ".predValue" : ".predScore");
    linF32(h, pre + "0", a, 1, S, S);
    run1d("af3_affinity_bias", S, AffinityBiasArgs{a, W(pre + "0Bias"), (uint)S, 1u});
    linF32(a, pre + "1", b, 1, S, S);
    run1d("af3_affinity_bias", S, AffinityBiasArgs{b, W(pre + "1Bias"), (uint)S, 1u});
    linF32(b, pre + "2", o + w, 1, S, 1);
    run1d("af3_affinity_bias", 1, AffinityBiasArgs{o + w, W(pre + "2Bias"), 1u, 0u});
  }
  const std::vector<float> res = download(o, 2), lw = download(W(P + ".logitsBinary"), 1), lb = download(W(P + ".logitsBinaryBias"), 1);
  AffinityOut out;
  out.value = res[0];
  out.logit = res[1] * lw[0] + lb[0];
  out.prob = 1.f / (1.f + std::exp(-out.logit));
  releaseScratch({"aff."});
  return out;
}
}  // namespace

AffinityResult affinityHead(const float* trunkPair, const float* sInputs, const float* rep, const float* binder,
                            const float* receptor, int n, const AffinityTap& tap) {
  if (flag("affinity.absent"))
    die("this boltz2 blob carries no affinity head: convert one with colabfold-jax's\n"
        "  converters.convert --model boltz2 --affinity-checkpoint boltz2_aff.ckpt");
  affinityRequire("affinity.m1"); affinityRequire("affinity.m2");
  AffinityResult r;
  r.m1 = affinityModule(trunkPair, sInputs, rep, binder, receptor, n, "affinity.m1", tap);
  r.m2 = affinityModule(trunkPair, sInputs, rep, binder, receptor, n, "affinity.m2", tap);
  r.value = 0.5f * (r.m1.value + r.m2.value);
  r.prob = 0.5f * (r.m1.prob + r.m2.prob);
  return r;
}
