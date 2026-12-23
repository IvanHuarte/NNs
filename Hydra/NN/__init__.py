# MAIN WRAPPERS
from .ARNN import ARNNWrapper
from .ARNN.FluxModules.ARSplit import ARSplit
from .ARNN.SingleModules.ARCNN import ARCNN
from .ARNN.SingleModules.ARCvT3 import ARCvT3
from .ARNN.SingleModules.ARMLP import ARMLP

############### NN.ARNN IMPORTATIONS #################
from .ARNN.SingleModules.ARViT import ARViT
from .ARNN.SingleModules.ARViT2D import ARViT2D
from .ARNN.Symm.ARSymm import ARZ2, ARC4v, ARTraslation
from .NN import NNWrapper

############### NN.NN IMPORTATIONS #################
from .NN.FluxModules import (
    Sequential,
    Sequivariant,
    SequivariantX,
    SingleModule,
    SplitTraining,
    Transversal,
)

# Importation of single modules
from .NN.SingleModules import (
    CMLP,
    CNN,
    CTWF,
    MLP,
    BackflowPairingHead,
    BoundedOutputHead,
    CappedOutputHead,
    CNNbinClsf,
    CNNClsf,
    CNNLiang,
    CNNPh,
    CNNSzabo,
    ComplexHead,
    CvT,
    CvT2,
    CvT3,
    CvTaps,
    CvTexp,
    CvTsquad,
    DeepOutputHead,
    EDPPh,
    Factorized,
    FactorMod,
    FinalFF,
    Jastrow_wrap,
    Mean,
    MPSHead,
    OutputHead,
    PairComplexHead,
    PCvT,
    PEPSHead,
    SiteHead,
    SpinBTTNHead,
    SpinMPSHead,
    SpinTTNHead,
    Sum,
    SzaboOutput,
    ViT2D,
    ViT2DSpins,
    VViT,
)

# Importation of symmetrization modules
from .NN.Symm import Z2, C4v, ContrastCap, Marshall, Real, Traslation
from .toolbox import CarreteSign, MarshallSign

############## NAMESPACES ################

__all_wrappers__ = [
    "NNWrapper",
    "ARNNWrapper",
]
__all_flux__ = [
    "SingleModule",
    "SplitTraining",
    "Sequential",
    "Sequivariant",
    "SequivariantX",
    "Transversal",
    "ARSplit",
]

__all_single__ = [
    "ARViT",
    "ARViT2D",
    "ARCvT3",
    "ARCNN",
    "ARMLP",
    "CNN",
    "CNNLiang",
    "CvT",
    "CvT2",
    "CvT3",
    "CvTsquad",
    "CvTaps",
    "CvTexp",
    "PCvT",
    "CTWF",
    "CNNPh",
    "EDPPh",
    "CNNClsf",
    "CNNbinClsf",
    "CNNSzabo",
    "MarshallSign",
    "CarreteSign",
    "MLP",
    "CMLP",
    "ViT2D",
    "ViT2DSpins",
    "VViT",
    "Factorized",
    "FactorMod",
    "Jastrow_wrap",
    "OutputHead",
    "SiteHead",
    "PairComplexHead",
    "MPSHead",
    "SpinMPSHead",
    "SpinTTNHead",
    "SpinBTTNHead",
    "PEPSHead",
    "DeepOutputHead",
    "ComplexHead",
    "BoundedOutputHead",
    "CappedOutputHead",
    "BackflowPairingHead",
    "SzaboOutput",
    "Sum",
    "Mean",
    "FinalFF",
]

__all_symm__ = [
    "ContrastCap",
    "Marshall",
    "Real",
    "C4v",
    "Z2",
    "Traslation",
    "TraslationAnchor",
    "ARTraslation",
    "ARZ2",
    "ARC4v",
]

# Modules that make the whole network autoregressive (ARNNWrapper on top)
__all_AR__ = ["ARViT", "ARViT2D", "ARCvT3", "ARCNN", "ARMLP", "ARSplit"]

__all__ = __all_flux__ + __all_single__ + __all_symm__ + __all_AR__

# Diccionarios de registro
REGISTRY_WRAPPERS = {
    "NNWrapper": NNWrapper,
    "ARNNWrapper": ARNNWrapper,
}

REGISTRY_FLUX = {
    "SingleModule": SingleModule,
    "SplitTraining": SplitTraining,
    "Sequential": Sequential,
    "Sequivariant": Sequivariant,
    "SequivariantX": SequivariantX,
    "Transversal": Transversal,
    "ARSplit": ARSplit,
}

REGISTRY_SINGLE = {
    "ARViT": ARViT,
    "ARViT2D": ARViT2D,
    "ARCvT3": ARCvT3,
    "ARCNN": ARCNN,
    "ARMLP": ARMLP,
    "CNN": CNN,
    "CNNLiang": CNNLiang,
    "CvT": CvT,
    "CvT2": CvT2,
    "CvT3": CvT3,
    "CvTsquad": CvTsquad,
    "CvTaps": CvTaps,
    "CvTexp": CvTexp,
    "PCvT": PCvT,
    "CTWF": CTWF,
    "CNNPh": CNNPh,
    "EDPPh": EDPPh,
    "CNNClsf": CNNClsf,
    "CNNbinClsf": CNNbinClsf,
    "CNNSzabo": CNNSzabo,
    "MarshallSign": MarshallSign,
    "CarreteSign": CarreteSign,
    "MLP": MLP,
    "CMLP": CMLP,
    "ViT2D": ViT2D,
    "ViT2DSpins": ViT2DSpins,
    "VViT": VViT,
    "Factorized": Factorized,
    "FactorMod": FactorMod,
    "Jastrow_wrap": Jastrow_wrap,
    "OutputHead": OutputHead,
    "SiteHead": SiteHead,
    "PairComplexHead": PairComplexHead,
    "MPSHead": MPSHead,
    "SpinMPSHead": SpinMPSHead,
    "SpinTTNHead": SpinTTNHead,
    "SpinBTTNHead": SpinBTTNHead,
    "PEPSHead": PEPSHead,
    "DeepOutputHead": DeepOutputHead,
    "ComplexHead": ComplexHead,
    "BoundedOutputHead": BoundedOutputHead,
    "CappedOutputHead": CappedOutputHead,
    "BackflowPairingHead": BackflowPairingHead,
    "FinalFF": FinalFF,
    "SzaboOutput": SzaboOutput,
    "Sum": Sum,
    "Mean": Mean,
}
REGISTRY_SYMM = {
    "ContrastCap": ContrastCap,
    "Marshall": Marshall,
    "Real": Real,
    "C4v": C4v,
    "Z2": Z2,
    "Traslation": Traslation,
    "ARTraslation": ARTraslation,
    "ARZ2": ARZ2,
    "ARC4v": ARC4v,
}


REGISTRY = {
    None: None,
    **REGISTRY_SINGLE,
    **REGISTRY_FLUX,
    **REGISTRY_SYMM,
    **REGISTRY_WRAPPERS,
}

# Diccionarios de modulos que necesitan argumentos externos
LATTICE_SIZE = {
    "lattice_size": [
        "CNN",
        "CNNLiang",
        "CvTaps",
        "CvTexp",
        "CNNPh",
        "EDPPh",
        "CNNClsf",
        "CNNbinClsf",
        "CNNSzabo",
        "MarshallSign",
        "CarreteSign",
        "Factorized",
        "FactorMod",
        "SzaboOutput",
        "BoundedOutputHead",
        "CappedOutputHead",
    ]
}

HILBERT = {"hilbert": ["ARViT", "ARViT2D", "ARCvT3", "ARCNN", "ARMLP"]}

# Autoregressive modules (they need the lattice and its sampling order)
LATTICE_SIZE["lattice_size"].extend(
    ("ARViT2D", "ARCvT3", "ARCNN", "ARMLP", "ARSplit", "ARTraslation", "ARC4v")
)

# Modulos de simetrizacion
LATTICE_SIZE["lattice_size"].extend(
    (
        "ARNNWrapper",
        "NNWrapper",
        "Traslation",
    )
)
HILBERT["hilbert"].extend(("ARNNWrapper",))


EXTERNAL_ARGS = {**LATTICE_SIZE, **HILBERT}

# Tags and relations used in Neural Network initialization
wrapper_submodule_dict = {
    "ARNNWrapper": "ARNN",
    "NNWrapper": "NN",
}

flux_submodule_dict = {
    "SingleModule": "Single",
    "SplitTraining": ["Modulus", "Phase"],
    "Sequential": "Seq",
    "Sequivariant": "SeqV",
    "SequivariantX": "SeqVX",
    "Transversal": "Trans",
    "ARSplit": ["Modulus", "Phase"],
}
symm_submodule_dict = {
    "ContrastCap": "ContrastCapWrap",
    "Marshall": "MarshallWrap",
    "Real": "RealWrap",
    "C4v": "C4vWrap",
    "Z2": "Z2Wrap",
    "Traslation": "TWrap",
    # autoregressive counterparts (Hydra builds them for AR networks)
    "ARTraslation": "TWrap",
    "ARZ2": "Z2Wrap",
    "ARC4v": "C4vWrap",
}
# Symmetry wrappers that act on the whole symmetrized amplitude: they must be
# the first "on" entry of symm_wrapper (the outermost wrapper).
OUTERMOST_SYMM = ("ContrastCap",)

undefined_submodule_number = [
    "Sequential",
    "Sequivariant",
    "SequivariantX",
    "Transversal",
]

submodule_tags = [
    "Wrap",  # symmetry wrappers (Z2, Traslation) built from symm_wrapper
    "ARNN",
    "NN",
    "Single",
    "Modulus",
    "Phase",
    "Seq",
    "SeqV",
    "SeqVX",
    "Trans",
]


def get_submodules(father, n_mod):
    if father == "NNWrapper":
        submodules = ["NN"]
    if father == "ARNNWrapper":
        submodules = ["ARNN"]
    if father == "Sequential":
        submodules = [f"Seq_{i}" for i in range(n_mod)]
    if father == "Sequivariant":
        submodules = [f"SeqV_{i}" for i in range(n_mod)]
    if father == "SequivariantX":
        submodules = [f"SeqVX_{i}" for i in range(n_mod)]
    elif father == "Transversal":
        submodules = [f"Trans_{i}" for i in range(n_mod)]
    elif father in ("SplitTraining", "ARSplit"):
        submodules = ["Modulus", "Phase"]
    elif father == "SingleModule":
        submodules = ["Single"]
    return submodules
