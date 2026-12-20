// ABLATION VARIANT of hho (translation-invariant ablation) for the integrity
// audit (optimsolution --audit --with-variants). Not listed among the methods.
// Since 2026 it is a subclass of HHO (methods/hho.h) with ti_ = true, so it
// always stays identical to hho except for the translation-invariant terms
// listed in hho.h:
//   |Xrand - 2 r2 X|                    -> |2 r2 (Xrand - X)|
//   (Xrabbit - Xm) - r3 (LB + r4 (UB-LB)) -> (LB + r4 (UB-LB)) + r3 (Xrabbit - Xm)
//   |J Xrabbit - X|                     -> |J (Xrabbit - X)|
//   |J Xrabbit - Xm|                    -> |J (Xrabbit - Xm)|
#pragma once
#include "../hho.h"

namespace optimsolution {

class HHO_TI : public HHO {
public:
    HHO_TI() { ti_ = true; }
    std::string methodShortName() const override { return "HHO_TI"; }
    std::string methodFullName()  const override { return "Harris Hawks Optimization [translation-invariant ablation]"; }
};

} // namespace optimsolution
