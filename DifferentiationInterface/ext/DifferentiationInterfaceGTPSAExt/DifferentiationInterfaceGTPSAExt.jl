module DifferentiationInterfaceGTPSAExt

import DifferentiationInterface as DI
using ADTypes: AutoGTPSA
using GTPSA: GTPSA, TPS, Descriptor, Dynamic, tpstype

DI.check_available(::AutoGTPSA) = true

include("onearg.jl")
include("twoarg.jl")

end
