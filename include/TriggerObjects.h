#pragma once

#include <stdexcept>
#include <string>
#include <type_traits>

#include <ROOT/RVec.hxx>

namespace trigger_objects {

    // Positions of the trigger objects of one type in NanoAOD's TrigObj collection.
    template <typename T>
    ROOT::RVec<int> indicesOfType(const ROOT::RVec<T>& id, int obj_id) {
        ROOT::RVec<int> indices;
        for (size_t n = 0; n < id.size(); ++n) {
            if (static_cast<int>(id[n]) == obj_id)
                indices.push_back(static_cast<int>(n));
        }
        return indices;
    }

    // One filter bit of the selected trigger objects. filterBits is Int_t in NanoAOD v12 and
    // ULong64_t later; the unsigned type of the same width keeps a set sign bit from reading as
    // higher bits.
    template <typename T>
    ROOT::RVec<bool> filterBit(const ROOT::RVec<T>& filterBits, const ROOT::RVec<int>& indices, int bit) {
        using U = std::make_unsigned_t<T>;
        if (bit < 0 || bit >= static_cast<int>(8 * sizeof(U)))
            throw std::runtime_error("trigger_objects::filterBit: bit " + std::to_string(bit) +
                                     " does not fit filterBits of " + std::to_string(8 * sizeof(U)) + " bits");
        ROOT::RVec<bool> result(indices.size());
        for (size_t n = 0; n < indices.size(); ++n)
            result[n] = ((static_cast<U>(filterBits[indices[n]]) >> bit) & U(1)) != U(0);
        return result;
    }

}  // namespace trigger_objects
