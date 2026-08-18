"""Statistical calibration harness.

Ground truth lives outside the implementation: every assertion compares against
closed-form values (binomial coverage, discrete uniform, geometric survival),
never against a recorded output of the code under test.
"""
