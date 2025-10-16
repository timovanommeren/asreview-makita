"""Render basic template."""

from asreviewcontrib.makita.template_base import TemplateBase
import pandas as pd
from asreview import load_dataset
import numpy as np
import warnings
from pathlib import Path
import dspy
from io import StringIO
from dotenv import load_dotenv
from openai import OpenAI
import random 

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
        
        # load dataset with the following columns: 'doi', 'title', 'abstract', 'label'
        dataset = pd.read_csv(fp_dataset)
         
        # # load the dataset
        #dataset = load_dataset(fp_dataset, dataset_id=Path(fp_dataset).name).get_df()
        
        # print(dataset.head())
        
        # # 1) define back end
        terms_path = Path(r'C:\Users\timov\Desktop\Utrecht\Utrecht\MSBBSS\thesis_timo\Synergy\.synergy_dataset_source\synergy-dataset-1.0\Sep_2021\search_terms.txt')
        search_terms_study = terms_path.read_text(encoding="utf-8").strip()
        
        
        # # client = OpenAI()

        # # response = client.responses.create(
        # #     model="gpt-4o-mini",
        # #     input="Write a one-sentence bedtime story about a unicorn."
        # # )

        # # print(response.output_text)
        
        
        # 2) configure dspy
        load_dotenv()  # Load environment variables from .env file
        
        lm = dspy.LM("openai/gpt-4o-mini", temperature=0.7)
        dspy.configure(lm=lm)
        
        class MakeAbstract(dspy.Signature):
            """Generate a fake abstract based on search terms and whether it should be included or not."""
            search_terms: str = dspy.InputField(desc="Boolean/keyword query used in the review")
            label_included: int = dspy.InputField(desc="1 if it would perfectly fit the review; 0 if it would be returned by the given search terms but not fit the review")
            extra_instructions: str = dspy.InputField(desc="")
            nonce: str = dspy.InputField() 
            jsonl: str = dspy.OutputField(desc='One-line JSON object: {"doi":"None","title":"...","abstract":"...","label_included":"1/0","reasoning":"..."}')

        make_abstract = dspy.ChainOfThought(MakeAbstract)
        
        # for i in range(2):

        #     df = pd.DataFrame(columns=['doi', 'title', 'abstract', 'label_included', 'reasoning'])

            #generate included abstract
        included = make_abstract(
            search_terms= search_terms_study,
            label_included=1,
            #nonce=f"run-{i}",
            extra_instructions=""
        ).jsonl

        #generate excluded abstract
        excluded = make_abstract(
            search_terms= search_terms_study,
            label_included=0,
            #nonce=f"run-{i}",
            extra_instructions=""
        ).jsonl
            
        #     try:
        #         # wrap strings with StringIO (also silences the pandas FutureWarning)
                    # df_included = pd.read_json(StringIO(included), lines=True, engine="python")
                    # df_excluded = pd.read_json(StringIO(excluded), lines=True, engine="python")

        #         both = pd.concat([df_included, df_excluded], ignore_index=True)
        #         df = pd.concat([df, both], ignore_index=True)
        
        #     except Exception as e:  # or use (ValueError, json.JSONDecodeError)
        #         warnings.warn(f"Skipping iteration {i}: invalid JSONL ({e})")
        #         continue
            
        #     # JSONL to CSV
        df_included = pd.read_json(included, lines=True)
        df_excluded = pd.read_json(excluded, lines=True)
        df = pd.concat([df_included, df_excluded])
    
        # #Create the first fake row
        # fake_row_1 = {
        #     'doi': 'https://doi.org/10.1234/fake.2023.0001',
        #     'title': 'Fake Study on Something Interesting 1',
        #     'abstract': 'This study explores something very interesting 1.',
        #     'label_included': 1,
        # }

        # fake_row_2= {
        #     'doi': 'https://doi.org/10.1234/fake.2023.0002',
        #     'title': 'Fake Study on Something Interesting 2',
        #     'abstract': 'This study explores something very interesting 2.',
        #     'label_included': 0,
        # }

        # # # Create a DataFrame for the fake row
        # fake_row_df = pd.DataFrame([fake_row_1, fake_row_2])

        # Concatenate the existing DataFrame with the fake row DataFrame
        dataset_llm = pd.concat([dataset, df], ignore_index=True)
        
        ## Create a string with the row numbers of the fake_row_df in dataset_llm
        llm_prior_idx = " ".join(map(str, range(len(dataset), len(dataset_llm))))    

        # # save dataset with LLM priors to file with same name as original dataset
        dataset_llm.to_csv(fp_dataset, index=False)
        
        # take randomly sampled prior index of one relevant and one irrelevant record from original dataset
        pos0 = np.where(dataset['label_included'].to_numpy() == 0)[0]
        pos1 = np.where(dataset['label_included'].to_numpy() == 1)[0]

        if len(pos0) == 0 or len(pos1) == 0:
            raise ValueError("Need at least one row with label_included==0 and one with ==1.")

        i0 = int(random.choice(pos0))
        i1 = int(random.choice(pos1))

        print(f"Using prior indices {i0} (label 0) and {i1} (label 1) from original dataset as minimal priors.")
        minimal_prior_idx = f"{i0} {i1}"

        # # save 2 datasets to folder
        # filepath_with_llm_priors = Path(fp_dataset.stem  + "_llm" + fp_dataset.suffix)
        
        #dataset_llm.to_csv(Path(fp_dataset.parent, filepath_with_llm_priors), index=False)

        return {
            "input_file": f"{fp_dataset.parent.name}/{fp_dataset.name}",
            #"input_file_llm": f"{fp_dataset.parent.name}/{filepath_with_llm_priors.name}",
            "input_file_stem": fp_dataset.stem,
            #"input_file_llm_stem": filepath_with_llm_priors.stem,
            "llm_prior_idx": llm_prior_idx,
            "minimal_prior_idx": minimal_prior_idx,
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
