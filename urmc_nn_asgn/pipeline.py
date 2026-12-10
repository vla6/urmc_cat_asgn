# urmc_nn_asgn/pipeline.py
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from sklearn.utils.validation import check_is_fitted

import urmc_nn_asgn.config as config
from urmc_nn_asgn.ordinal_nn_encoder import OrdinalNNEncoder

class NNColumnTransformer(ColumnTransformer):
    """ColumnTransformer with helpers for neural network categorical metadata."""

    def get_cat_col_indices(self) -> dict[str, int]:
        """Return {col_name: output_col_index} for ordinal categorical columns."""
        # Use fitted transformers_ if available, otherwise fall back to unfitted transformers
        transformers = getattr(self, "transformers_", self.transformers)

        col_indices: dict[str, int] = {}
        offset = 0

        for name, _, cols in transformers:
            if name == "cat":
                for i, col in enumerate(cols):
                    col_indices[col] = offset + i
                break
            offset += len(cols)

        return col_indices
    
    def get_cat_cardinalities(self) -> dict[str, int]:
        """Return {col_name: num_embeddings} from the fitted OrdinalNNEncoder."""
        check_is_fitted(self)
        cat_pipe = self.named_transformers_["cat"]
        encoder: OrdinalNNEncoder = cat_pipe.named_steps["ordinal_nn"]
        cat_cols = list(self.get_cat_col_indices().keys())

        # Adjust attribute name below if OrdinalNNEncoder exposes cardinalities differently
        # (e.g., encoder.categories_, encoder.n_categories_, or encoder.cardinalities_)
        if hasattr(encoder, "n_categories_"):
            counts = encoder.n_categories_
        elif hasattr(encoder, "categories_"):
            counts = [len(cats) for cats in encoder.categories_]
        else:
            raise AttributeError("Could not infer category counts from OrdinalNNEncoder.")

        return {col: int(count) for col, count in zip(cat_cols, counts)}

def build_nn_preprocessing_pipeline(
    categorical_features: list[str] = config.DATA_COLS_CAT,
    numeric_features: list[str] = config.DATA_COLS_CONT,
    binary_features: list[str] = config.DATA_COLS_BINARY,
    encode_missing_unknown: str = "separate",
    ) -> NNColumnTransformer:
    """Creates a ColumnTransformer pipeline for neural network preprocessing.

    - Categorical features are encoded using OrdinalNNEncoder.
    - Numeric features are imputed with the median and standard-scaled.
    - Binary features are passed through
    """

    # Categorical Pipeline
    cat_pipeline = Pipeline(
        steps=[("ordinal_nn",
                OrdinalNNEncoder(encode_missing_unknown=encode_missing_unknown,
                                 dtype=np.int64))]
    )

    # Numeric Pipeline
    num_pipeline = Pipeline(steps=[("scaler", RobustScaler()),])

    preprocessor = NNColumnTransformer(
        transformers=[
            ("cat", cat_pipeline, categorical_features),
            ("num", num_pipeline, numeric_features),
            ("bin", "passthrough", binary_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    
    return preprocessor


