"""Render basic template."""

from asreviewcontrib.makita.template_base import TemplateBase
import pandas as pd
from asreview import load_dataset
import warnings
from pathlib import Path
import dspy


class TemplateLLM(TemplateBase):
    template_file = "template_basic_llm.txt.template"

    def __init__(
        self,
        ai,
        classifier,
        feature_extractor,
        querier,
        balancer,
        n_runs,
        n_prior_included=None,
        n_prior_excluded=None,
        **kwargs,
    ):
        self.ai = ai
        self.classifier = classifier
        self.feature_extractor = feature_extractor
        self.querier = querier
        self.balancer = balancer
        self.n_prior_included = n_prior_included
        self.n_prior_excluded = n_prior_excluded
        self.n_runs = n_runs
        super().__init__(**kwargs)

    def get_dataset_specific_params(self, index, fp_dataset):
        """Prepare dataset-specific parameters. These parameters are provided to the
        template once for each dataset."""
        
        # load the dataset
        dataset = load_dataset(fp_dataset, dataset_id=Path(fp_dataset).name).get_df()
        
        # 1) define back end
        
    #     terms_path = Path(location_search_terms)
    # search_terms = terms_path.read_text(encoding="utf-8").strip()
        
    #     lm = dspy.LM("openai/gpt-4o-mini", api_key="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")
    #     dspy.configure(lm=lm)
        
    #     class MakeAbstract(dspy.Signature):
    #     """Generate one JSONL line with a synthetic title+abstract for a paper matched by the given search terms."""
    #     search_terms: str = dspy.InputField(desc="Boolean/keyword query used in the review")
    #     label_included: int = dspy.InputField(desc="1 if it would perfectly fit the review; 0 if it would be returned by the given search terms but not fit the review")
    #     extra_instructions: str = dspy.InputField(desc="")
    #     jsonl: str = dspy.OutputField(desc='One-line JSON object: {"doi":"None","title":"...","abstract":"...","label_included":"1/0","reasoning":"..."}')

    #     make_abstract = dspy.ChainOfThought(MakeAbstract)
    
        # Create the first fake row
        fake_row_1 = {
            'dataset_id': 'fake_dataset_1.csv',
            'duplicate_of': None,
            'title': 'Fake Study on Something Interesting 1',
            'abstract': 'This study explores something very interesting 1.',
            'authors': [],
            'keywords': [],
            'year': 2023,
            'doi': 'https://doi.org/10.1234/fake.2023.0001',
            'url': None,
            'included': 0,
            'record_id': 1
        }

        # Create the second fake row
        fake_row_2 = {
            'dataset_id': 'fake_dataset_2.csv',
            'duplicate_of': None,
            'title': 'Fake Study on Something Interesting 2',
            'abstract': 'This study explores something very interesting 2.',
            'authors': [],
            'keywords': [],
            'year': 2023,
            'doi': 'https://doi.org/10.1234/fake.2023.0002',
            'url': None,
            'included': 0,
            'record_id': 2
        }

        # Create a DataFrame for the fake row
        fake_row_df = pd.DataFrame([fake_row_1, fake_row_2])

        # Concatenate the existing DataFrame with the fake row DataFrame
        dataset_llm = pd.concat([dataset, fake_row_df], ignore_index=True)
        
        ## Create a string with the row numbers of the fake_row_df in dataset_llm
        llm_prior_idx = " ".join(map(str, range(len(dataset), len(dataset_llm))))    
                
        # save 2 datasets to folder
        filepath_with_llm_priors = Path(fp_dataset.stem  + "_llm" + fp_dataset.suffix)
        
        dataset_llm.to_csv(Path(fp_dataset.parent, filepath_with_llm_priors), index=False)

        return {
            "input_file": f"{fp_dataset.parent.name}/{fp_dataset.name}",
            "input_file_llm": f"{fp_dataset.parent.name}/{filepath_with_llm_priors.name}",
            "input_file_stem": fp_dataset.stem,
            "input_file_llm_stem": filepath_with_llm_priors.stem,
            "llm_prior_idx": llm_prior_idx,
            "model_seed": self.model_seed + index,
            "prior_seed": self.prior_seed,
        }

    def get_template_specific_params(self, params):
        """Prepare template-specific parameters. These parameters are provided to the
        template only once."""

        base_params = {
            "n_runs": self.n_runs if self.n_runs is not None else 1,
            "datasets": params,
            "n_query": self.n_query,
            "n_stop": self.n_stop,
            "n_prior_included": self.n_prior_included,
            "n_prior_excluded": self.n_prior_excluded,
            "output_folder": self.paths.output_folder,
            "scripts_folder": self.paths.scripts_folder,
            "version": self.__version__,
        }

        if self.classifier or self.querier or self.balancer or self.feature_extractor:
            base_params.update(
                {
                    "classifier": self.classifier,
                    "feature_extractor": self.feature_extractor,
                    "querier": self.querier,
                    "balancer": self.balancer,
                }
            )
        else:
            base_params["ais"] = [self.ai] if not isinstance(self.ai, list) else self.ai

        return base_params

