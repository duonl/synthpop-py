# Logging and progress bar

## 1. Introduction
The user needs as a way to see that the synthesis is running. The user also need to know what has happened during synthesis.
This information can be used to troubleshoot or to understand synthpop-py.

## 2. Input and output
The logging should not contain the observed data. 
The user provides no input for logging.

The log messages can be based on the following inputs:
- explicit arguments to method that creates the log messages:
    - the message
    - parameters to the message
- data automatically captured using introspection (this is done by the `logging` module or packages), for example:
    - name of the file where the message is created
    - line number where the message is created
    - class name and method name where the message is created
- other automatically captured (by the `logging` module) data, for example:
    - process name and ID
    - timestamp
    - thread name and ID
- context data specific to synthpop-py:
    - for now it's only the name of the column being fit.
    

The log messages are passed on to the `logging` module, so that user can handle log messages in the usual way for python packages.
The output should be formatted in a user-friendly way and displayed in the console by default.

With the default settings:
- The users sees a progressbar indicating the progress on the level of columns.
- the log messages are displayed in the console in a user-friendly format (colors, layout, looks).
- only warning messages (and errors) are displayed to the user.
- log messages that are related to a specific column mention that column.


## 3. placement of info messages
For info messages the following rules apply:
- info messages are send from methods that are part of the public API, so that the user can match the message with methods shown in the docs.
    - this implies that for example `_LeafNodeSampler` and `_build_feature_matrix` do not send info messages.
- each public method sends at most one info message. This avoids flooding with info messages.
    - so if a method is reimplemented in a child class, either the parent method or the child method sends the info message, but not both.
- special methods ( `__init__`) do not send info messages.
- public methods to implement an API that we did not define do not send info messages.
    - for example: `get_feature_names_out` should not send an info message.
- public methods that already make it obvious to the user that they succeeded should not send info messages:
    - for example, there can be little doubt that a plotting function has finished. It shows a plot when it's done.
- info messages are send at the end of a method (the last line before `return`), so that it reports what has been done.
- suppose that the last thing a public method does before it returns is calling another public method. For example in `CartMethod.fit`:
    ```python
    self.method_.fit(X_dict, y_array)
    return self
    ```
    CartMethod.fit should not send an info message in this situation to avoid uninformative messages.
    If CartMethod.fit would send an info message, it would merely confirm that `return` works.

    However the situation in  `CartMethod.transform` is different:
    ```python
     result = self.method_.transform(X_dict)

    return pd.Series(
        result,
        index=X.index,
        name=self.target_name_,
        dtype=self.target_dtype_
    )
    ```
    Creating a `pandas` series is a step in the process. It is something that can cause an error or take time (since there might be significant memory allocations)
    `CartMethod.transform` should send a info message in this case:
    ```python

    result = pd.Series(self.method_.transform(X_dict),
        index=X.index,
        name=self.target_name_,
        dtype=self.target_dtype_)

    logger.info("CartMethod.transform complete")

    return result
    ```

The following is an exhaustive list of methods (in version 1.0.0) that should send an info message:
- `Synthesiser.fit`
- `Synthesiser.generate`
- `TreeClassifierMethod/TreeRegressorMethod.fit`
    - the `transform` method does not send an info message, because `post_synth_transform` is done directly before return.
    The info message in `CartMethod.transform` still makes it clear to the user that this step is completed. 
- `CartMethod.transform`
- `PCAEncoder/MeanEncoder.fit`
- `PCAEncoder/MeanEncoder.transform`
- `ReplaceMissingWithValue/MissingValuePredictor.prepare_data_for_fit`
- `ReplaceMissingWithValue/MissingValuePredictor.post_synth_transform`
- `CopyMethod.fit`
- `CopyMethod.transform`
- `SampleMethod.fit`
- `SampleMethod.transform`

## 4. debug messages

Debug messages should be helpful to diagnose unexpected behaviour. 
Debug messages may be put in non-public methods.
They should only be emitted to diagnose a condition that would otherwise be very hard to diagnose.
Debug messages should only be placed when the following criteria are met:
- The situation is known to be related to multiple bugs or unexpected behaviours.
- The user has no obvious/easy other way to become aware of this situation:
    - no warning from pandas, numpy, or sklearn
    - nothing in the observed behaviour directly points to this situation.

The following is an exhaustive list where debug messages should be placed (in version 1.0.0):
- in `set_root_seed`, when `seed` is `None`. This might indicate reproducibility problems.
- in `_BaseEncoder._apply_mapping`, when `X_val` is completely missing.
    - This is conceptually unusual, and is related to previous bugs.
    - the code gives no error or warning in this situation. 
- in `PCAEncoder.fit`, when `X_val` is completely `nan`
- in `MeanEncoder.fit`, when `valid_targets.size == 0`
    - While this might be an aspect of the data, it has triggered bugs or cause unexpected results.
    - It is unlikely that the user finds this out about the data, even if the user prints the data to the console.
- in `tree_utils._fit_decision_tree_with_reachable_leaves`, every time it retries to fit the tree.
    - This could be the cause of performance troubles, or a consequence of other bugs.
    - There is no other way to know that this is happening.

## 5. content and context of log messages

- log messages that are about a specific column should have an attribute with that column name.
    - this is valuable information for the log messages.
    - this allows the user to filter based on column
- info messages should have the following format: "{class_name}.{method_name} completed".
- debug messages should have roughly this format: "{class_name}.{method_name}: {parameter name} is {condition}"

**implementation tip:** method names can be captured when calling `logger.log`, so there is no need to manually write the method and class name in the log messages.

## 6. warnings
The exact placement and content of warning messages is not in the scope of this document.
The warnings should:
- be compatible and consistent with the debug and info messages.
- be compatible with the progressbar
- supply the context of the warning in the same way that info and debug messages do.

## 7. progressbar
There should be a progressbar to inform the user of the progress of the entire synthesis process.
This progressbar must:
- be enabled by default.
- show which column is currently being fit.
- show how many columns are still to be fit.
- show how many columns have been fit.
- always show something that moves (something like a spinner) to prove that the process is still alive.


## 8. user interaction

The user should:
- have a quick and easy way to prevent log handling to be configured. This should also disable the progress bar.
- be able to configure logging the usual way (applying the code from the docs about the `logging` module should yield the same results.)
