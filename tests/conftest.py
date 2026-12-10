"""Suite-wide test configuration."""


def pytest_configure(config):
    """Keep pipeline nulls at 1000 genes in tests (production default is
    10000) so test runs and CI stay fast. Set at configure time so that
    module- and session-scoped fixtures that run the pipeline see it too."""
    from circ.rhythmicity import pipeline

    pipeline.DEFAULT_NULL_SIZE = 1000
