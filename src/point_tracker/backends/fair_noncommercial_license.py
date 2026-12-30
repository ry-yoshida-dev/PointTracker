from license_kit import (
    LicenseDefinition,
    LicenseTerms,
    ObligationCondition,
    ObligationTrigger,
    Permission,
    WorkScope,
)

FAIR_NONCOMMERCIAL_LICENSE: LicenseDefinition = LicenseDefinition(
    title="FAIR Noncommercial Research License",
    short_title="FAIR Noncommercial Research License",
    identifier="LicenseRef-FAIR-Noncommercial-Research",
    url="https://github.com/facebookresearch/cowtracker2/blob/main/LICENSE",
    terms=LicenseTerms(
        commercial_use=Permission.PROHIBITED,
        non_research_use=Permission.PROHIBITED,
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
License of Meta's FAIR team, "v1 Last Updated: October 16, 2024", read in December 2026.

It grants a license "to use, reproduce, distribute, copy, create derivative works of, and make modifications to the
Research Materials" (1.a), but "You will not use the Research Materials or any outputs or results of the Research
Materials in connection with any commercial uses or for any uses other than Noncommercial Research Uses" (1.b.i), which
are "noncommercial research use cases related to research, development, education, processing, or analysis" that are
"not primarily intended for commercial advantage or monetary compensation to you or others". The tracks a model under it
gives are such outputs. Who publishes research with the materials "must acknowledge the use" (1.b.iii), given here as
attribution, and "any derivative works thereof" are distributed "only [...] under the terms of this Agreement" with a
copy of it (1.b.ii). Terms without an item here: the FAIR Acceptable Use Policy it incorporates (1.b.iv) forbids, among
others, military, weapon, nuclear and espionage use and the "operation of critical infrastructure, transportation
technologies, or heavy machinery", and suing Meta over the materials ends the license (5.b).
"""
