# Diagnosing unexpected outcomes
In this document we demonstrate how you can diagnose why synthpop-py is not doing what you want.
These examples are only relevant if you are experiencing troubles or want to better understand how synthpop-py works.

## showing more log messages

## filtering log messages

## include warnings from scikit-learn, pandas, and numpy in the output

## disable automatic output configuration
Synthpop-py automatically configures some handling of log messages to help users that use synthpop-py in scripts or notebooks to make synthetic data.
This might cause problems if you configure logging yourself, because you are for example making an application that uses synthpop-py as a library.

You can disable automatic configuration of log handling to make synthpop-py suitable as library as follows: