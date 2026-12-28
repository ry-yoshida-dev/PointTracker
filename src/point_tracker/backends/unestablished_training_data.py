from license_kit import LicenseDefinition, LicenseTerms, Permission

UNESTABLISHED_TRAINING_DATA: LicenseDefinition = LicenseDefinition(
    title="Training data whose terms are not established, as they bear on weights trained on it",
    short_title="Unestablished training data terms",
    identifier="LicenseRef-Unestablished-Training-Data",
    url=None,
    terms=LicenseTerms(
        commercial_use=Permission.UNSPECIFIED,
        non_research_use=Permission.UNSPECIFIED,
        ai_training=Permission.ALLOWED,
        modification=Permission.ALLOWED,
        redistribution=Permission.ALLOWED,
        modified_redistribution=Permission.ALLOWED,
        network_service=Permission.ALLOWED,
        attribution=None,
        modification_notice=None,
        source_disclosure=None,
        downstream_terms=None,
        share_alike=None,
    ),
)
"""
Terms of training data that is not published, or whose terms ``license_kit.DatasetTerms`` does not define.

As ``DatasetTerms`` does for datasets without published terms, commercial and other non-research use of the weights is
unspecified, so a ``UsePolicy`` refuses it unless it accepts unspecified uses.
"""
