#pragma once

#include <stdexcept>
#include <vector>

#include <ROOT/RVec.hxx>

// Keep/drop pruning of NanoAOD's GenPart collection, with the rules of CMSSW's GenParticlePruner:
// rules apply in order, each to the particles its selection accepts, optionally extended to their
// mothers (one generation or all ancestors) or daughters (one generation or all descendants).
// The mother index of a kept particle points to its nearest kept ancestor (-1 if none).
namespace gen_pruning {
    enum class Extend : int { None = 0, Mothers = 1, Ancestors = 2, Daughters = 3, Descendants = 4 };

    inline void Mark(ROOT::RVec<bool>& kept,
                     const ROOT::RVec<int>& mother,
                     const std::vector<std::vector<int>>& daughters,
                     int idx,
                     bool keep,
                     Extend extend) {
        kept[idx] = keep;
        if (extend == Extend::Mothers || extend == Extend::Ancestors) {
            size_t steps = 0;
            for (int m = mother[idx]; m >= 0; m = mother[m]) {
                if (++steps > mother.size())
                    throw std::runtime_error("gen_pruning: the mother indices form a cycle");
                kept[m] = keep;
                if (extend == Extend::Mothers)
                    break;
            }
        } else if (extend == Extend::Daughters || extend == Extend::Descendants) {
            std::vector<int> stack(daughters[idx].begin(), daughters[idx].end());
            size_t visits = 0;
            while (!stack.empty()) {
                if (++visits > mother.size())
                    throw std::runtime_error("gen_pruning: the mother indices form a cycle");
                const int d = stack.back();
                stack.pop_back();
                kept[d] = keep;
                if (extend == Extend::Descendants)
                    stack.insert(stack.end(), daughters[d].begin(), daughters[d].end());
            }
        }
    }

    // Positions of the kept particles. selections[r][i]: rule r selects particle i.
    template <typename M>
    ROOT::RVec<int> KeptIndices(const ROOT::RVec<M>& mother_in,
                                const std::vector<ROOT::RVec<bool>>& selections,
                                const std::vector<int>& keep,
                                const std::vector<int>& extend) {
        const size_t n = mother_in.size();
        if (selections.size() != keep.size() || keep.size() != extend.size())
            throw std::runtime_error("gen_pruning::KeptIndices: inconsistent rules");
        ROOT::RVec<int> mother(n);
        std::vector<std::vector<int>> daughters(n);
        for (size_t i = 0; i < n; ++i) {
            mother[i] = static_cast<int>(mother_in[i]);
            if (mother[i] >= static_cast<int>(n) || mother[i] == static_cast<int>(i))
                throw std::runtime_error("gen_pruning::KeptIndices: invalid mother index");
            if (mother[i] >= 0)
                daughters[mother[i]].push_back(static_cast<int>(i));
        }
        ROOT::RVec<bool> kept(n, false);
        for (size_t r = 0; r < selections.size(); ++r) {
            if (selections[r].size() != n)
                throw std::runtime_error("gen_pruning::KeptIndices: a selection has another size than GenPart");
            for (size_t i = 0; i < n; ++i) {
                if (selections[r][i])
                    Mark(kept, mother, daughters, static_cast<int>(i), keep[r] != 0, static_cast<Extend>(extend[r]));
            }
        }
        ROOT::RVec<int> indices;
        for (size_t i = 0; i < n; ++i) {
            if (kept[i])
                indices.push_back(static_cast<int>(i));
        }
        return indices;
    }

    // The mother index of each kept particle in the pruned collection: its nearest kept ancestor.
    template <typename M>
    ROOT::RVec<M> RemapMothers(const ROOT::RVec<M>& mother, const ROOT::RVec<int>& kept_indices) {
        std::vector<int> new_index(mother.size(), -1);
        for (size_t k = 0; k < kept_indices.size(); ++k)
            new_index[kept_indices[k]] = static_cast<int>(k);
        ROOT::RVec<M> result(kept_indices.size());
        for (size_t k = 0; k < kept_indices.size(); ++k) {
            int m = static_cast<int>(mother[kept_indices[k]]);
            size_t steps = 0;
            while (m >= 0 && new_index[m] < 0) {
                if (++steps > mother.size())
                    throw std::runtime_error("gen_pruning: the mother indices form a cycle");
                m = static_cast<int>(mother[m]);
            }
            result[k] = static_cast<M>(m >= 0 ? new_index[m] : -1);
        }
        return result;
    }
    // A GenPart column reduced to the kept particles.
    template <typename T>
    ROOT::RVec<T> TakeKept(const ROOT::RVec<T>& values, const ROOT::RVec<int>& kept_indices, size_t n_gen) {
        if (values.size() != n_gen)
            throw std::runtime_error("gen_pruning::TakeKept: a GenPart column has another size than GenPart");
        return ROOT::VecOps::Take(values, kept_indices);
    }

    // An index into the full GenPart collection (of a reconstructed object, a mother) mapped to the
    // pruned one: the position of the particle, or -1 if it was dropped.
    template <typename I>
    ROOT::RVec<I> RemapIndices(const ROOT::RVec<I>& indices, const ROOT::RVec<int>& kept_indices, size_t n_gen) {
        std::vector<int> new_index(n_gen, -1);
        for (size_t k = 0; k < kept_indices.size(); ++k)
            new_index[kept_indices[k]] = static_cast<int>(k);
        ROOT::RVec<I> result(indices.size());
        for (size_t i = 0; i < indices.size(); ++i) {
            const int idx = static_cast<int>(indices[i]);
            if (idx >= static_cast<int>(n_gen))
                throw std::runtime_error("gen_pruning::RemapIndices: an index beyond GenPart");
            result[i] = static_cast<I>(idx >= 0 ? new_index[idx] : -1);
        }
        return result;
    }
}  // namespace gen_pruning
