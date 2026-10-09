"""
sbml.py — SBML Level 3 export for the toggle switch (BioModels-compatible).

Generates a minimal, valid SBML document without extra dependencies so the
model can be consumed by RoadRunner, COPASI, Tellurium, VCell, or any
SBML-compatible toolchain (RoadRunner, COPASI, Tellurium, VCell).
"""

from __future__ import annotations

from typing import Dict, Optional
import xml.etree.ElementTree as ET
from xml.dom import minidom

from .model import DEFAULT_PARAMS

SBML_NS = "http://www.sbml.org/sbml/level3/version2/core"


def toggle_to_sbml(
    params: Optional[Dict[str, float]] = None,
    model_id: str = "genetic_toggle_switch",
    compartment_size: float = 1.0,
) -> str:
    """Return SBML Level 3 Version 2 string for the 4-species toggle."""
    p = dict(DEFAULT_PARAMS)
    p.update({k: float(v) for k, v in (params or {}).items() if k in p})

    ET.register_namespace("", SBML_NS)
    sbml = ET.Element(f"{{{SBML_NS}}}sbml", level="3", version="2")
    model = ET.SubElement(sbml, "model", id=model_id, name="Genetic toggle switch")

    comps = ET.SubElement(model, "listOfCompartments")
    ET.SubElement(comps, "compartment", id="cell", size=str(compartment_size),
                  constant="true")

    species = ET.SubElement(model, "listOfSpecies")
    for sid, init in (("mRNA_A", 0.0), ("mRNA_B", 0.0), ("A", 0.0), ("B", 0.0)):
        ET.SubElement(species, "species", id=sid, compartment="cell",
                      initialConcentration=str(init), hasOnlySubstanceUnits="false",
                      boundaryCondition="false", constant="false")

    plist = ET.SubElement(model, "listOfParameters")
    for pid, val in p.items():
        ET.SubElement(plist, "parameter", id=pid, value=repr(val), constant="true")

    rlist = ET.SubElement(model, "listOfReactions")
    hill_A = f"(Kd^n/(Kd^n + A^n))"
    hill_B = f"(Kd^n/(Kd^n + B^n))"
    reactions = [
        ("J_tx_A", "", "mRNA_A", f"tx_A*{hill_B}+leakiness"),
        ("J_tx_B", "", "mRNA_B", f"tx_B*{hill_A}+leakiness"),
        ("J_tl_A", "mRNA_A", "mRNA_A,A", "tl_A*mRNA_A"),
        ("J_tl_B", "mRNA_B", "mRNA_B + B", "tl_B*mRNA_B"),
        ("J_deg_mA", "mRNA_A", "", "deg_mRNA*mRNA_A"),
        ("J_deg_mB", "mRNA_B", "", "deg_mRNA*mRNA_B"),
        ("J_deg_A", "A", "", "deg_protein*A"),
        ("J_deg_B", "B", "", "deg_protein*B"),
    ]
    for rid, reactants, products, math in reactions:
        r = ET.SubElement(rlist, "reaction", id=rid, reversible="false")
        if reactants:
            rl = ET.SubElement(r, "listOfReactants")
            for s in reactants.replace("+", " ").replace(",", " ").split():
                ET.SubElement(rl, "speciesReference", species=s.strip(),
                              stoichiometry="1", constant="true")
        if products:
            pl = ET.SubElement(r, "listOfProducts")
            for s in products.replace("+", " ").replace(",", " ").split():
                ET.SubElement(pl, "speciesReference", species=s.strip(),
                              stoichiometry="1", constant="true")
        kl = ET.SubElement(r, "kineticLaw")
        ET.SubElement(kl, "math", xmlns="http://www.w3.org/1998/Math/MathML")

    raw = ET.tostring(sbml, encoding="unicode")
    return minidom.parseString(raw).toprettyxml(indent="  ")
