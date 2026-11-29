"""Feature-group construction and consistent masking for expanded lab comparisons."""
import numpy as np

FEATURES = ['sodium', 'potassium', 'glucose', 'creatinine', 'hemoglobin', 'platelets', 'white_blood_cells', 'bicarbonate', 'urea_nitrogen', 'albumin']
EXTRA = {50813: ('lactate', {'mmol/l'}), 50885: ('bilirubin_total', {'mg/dl'}), 51237: ('inr', {'', 'ratio'}), 51275: ('ptt', {'seconds', 'sec'}), 50861: ('alt', {'u/l', 'iu/l'}), 50878: ('ast', {'u/l', 'iu/l'}), 51277: ('rdw', {'%'}), 50902: ('chloride', {'meq/l'}), 50893: ('calcium_total', {'mg/dl'}), 50868: ('anion_gap', {'meq/l'})}

LAB_NAMES = [*FEATURES, *[name for name, _ in EXTRA.values()]]
VARIANTS = ["original_labs", "expanded_labs", "expanded_trends"]
STATS = ["last", "first", "minimum", "maximum", "change", "count",
         "hours_since_last_measurement"]


def build_features(cohort, summaries, variant):
    """Build raw feature rows and the schema used by masking and attribution.

    cohort supplies age and hadm_id; summaries is indexed by admission and lab.
    Last-value designs use one value per lab; expanded_trends uses seven
    summaries. Return (matrix, schema) in the cohort row order.
    """
    labs = LAB_NAMES[:10] if variant == "original_labs" else LAB_NAMES
    stats = STATS if variant == "expanded_trends" else ["last"]
    columns = [cohort.age.to_numpy(float)]
    names = ["age"]
    groups = []
    count_columns = []
    last_columns = []
    for lab in labs:
        part = summaries.xs(lab, level="feature").reindex(cohort.hadm_id)
        indices = []
        for stat in stats:
            value = part[stat].to_numpy(float)
            # No observed events means count zero; absent numeric summaries stay NaN.
            if stat == "count":
                value = np.nan_to_num(value, nan=0.)
            indices.append(len(columns))
            if stat == "last":
                last_columns.append(len(columns))
            if stat == "count":
                count_columns.append(len(columns))
            columns.append(value)
            names.append(f"{lab}__{stat}")
        groups.append(indices)
    return np.column_stack(columns), {
        "names": names, "labs": labs, "groups": groups,
        "count_columns": count_columns, "last_columns": last_columns,
    }


def mask_labs(x, schema, uniform, rate):
    """Return a copy of x with selected observed laboratory groups removed.

    uniform contains fixed patient-by-lab random draws; rate is the removal
    probability. Reusing draws pairs stress-test comparisons. Counts become zero
    and other group summaries become NaN; context and vital columns stay visible.
    """
    result = x.copy()
    for lab, group, last in zip(schema["labs"], schema["groups"], schema["last_columns"]):
        # Remove an observed lab as one group, including its values, trends, and recency.
        selected = (uniform[:, LAB_NAMES.index(lab)] < rate) & np.isfinite(x[:, last])
        result[np.ix_(selected, group)] = np.nan
        for index in set(group) & set(schema["count_columns"]):
            result[selected, index] = 0.
    return result


class GroupedMasker:
    """Mirror raw lab-group removal in the imputed/scaled neural input."""

    def __init__(self, preprocessor, schema):
        """Store fitted transform statistics and raw lab-group column mappings.
        """
        self.preprocessor = preprocessor
        self.schema = schema

    def __call__(self, batch, rng, maximum_rate):
        """Apply consistent group masking to a transformed training batch.

            batch contains scaled values followed by missingness flags. Modify this
            training copy in place and return it. Each row draws its own removal
            rate up to maximum_rate; count zero remains an observed summary.
        """
        schema = self.schema
        draws = rng.random((len(batch), len(schema["groups"])))
        mask = draws < rng.uniform(0, maximum_rate, (len(batch), 1))
        numeric_width = len(schema["names"])
        for group_number, group in enumerate(schema["groups"]):
            selected = np.flatnonzero(mask[:, group_number])
            indices = np.array(group, int)
            # Combined input is [scaled numerics, missing flags]; age has no appended flag.
            flags = numeric_width + indices - 1
            batch[np.ix_(selected, indices)] = self.preprocessor.missing_numeric[indices]
            batch[np.ix_(selected, flags)] = 1.
            # Removing a lab sets count to zero, while its other summaries become missing.
            for index in set(group) & set(schema["count_columns"]):
                bounded_zero = np.clip(0., self.preprocessor.lower[index], self.preprocessor.upper[index])
                batch[selected, index] = (bounded_zero-self.preprocessor.mean[index])/self.preprocessor.std[index]
                batch[selected, numeric_width+index-1] = 0.
        return batch
