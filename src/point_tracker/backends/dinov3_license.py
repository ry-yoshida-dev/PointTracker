from license_kit import (
    LicenseDefinition,
    LicenseTerms,
    ObligationCondition,
    ObligationTrigger,
    Permission,
    WorkScope,
)

DINOV3_LICENSE: LicenseDefinition = LicenseDefinition(
    title="DINOv3 License",
    short_title="DINOv3 License",
    identifier="LicenseRef-DINOv3",
    url="https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md",
    terms=LicenseTerms(
        commercial_use=Permission.CONDITIONAL,
        non_research_use=Permission.CONDITIONAL,
        ai_training=Permission.ALLOWED,
        modification=Permission.ALLOWED,
        redistribution=Permission.ALLOWED,
        modified_redistribution=Permission.ALLOWED,
        network_service=Permission.ALLOWED,
        attribution=ObligationCondition(trigger=ObligationTrigger.ANY_USE, scope=WorkScope.ANY_FORM),
        modification_notice=None,
        source_disclosure=None,
        downstream_terms=None,
        share_alike=ObligationCondition(trigger=ObligationTrigger.REDISTRIBUTION, scope=WorkScope.MODIFIED_WORK),
    ),
)
"""
License of Meta for DINOv3, "Last Updated: August 19, 2025", read in December 2026.

It grants a license "to use, reproduce, distribute, copy, create derivative works of, and make modifications to the DINO
Materials" (1.a) and restricts no commercial use as such, but forbids "any activities subject to the International
Traffic in Arms Regulations (ITAR) or end uses prohibited by Trade Controls, including those related to military or
warfare purposes, nuclear industries or applications, espionage, or the development or use of guns or illegal weapons"
(1.b.v), hence ``CONDITIONAL``. Who publishes research with the materials "must acknowledge the use" (1.b.ii), given
here as attribution, and "any derivative works thereof" are distributed "only [...] under the terms of this Agreement"
with a copy of it (1.b.i). Two terms have no item here: the materials may not be reverse engineered (1.b.iv), and suing
Meta over them ends the license (5.b).
"""
