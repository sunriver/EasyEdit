import json

import pandas as pd
import hydra
from omegaconf import DictConfig
import random
from steer.datasets.dataset_loader import DatasetLoader
from steer.vector_generators.vector_generators import BaseVectorGenerator
from steer.vector_appliers.vector_applier import BaseVectorApplier
from steer.evaluate.evaluate import Evaluator
import os

from steer.utils.steer_eval_utils import color, process_orig, evaluate_steer_eval, evaluate_steer_eval_parallel, eval_parallel_enabled, load_steer_eval_datasets, get_prompt
from steer.utils.rq3_decode_log import maybe_make_logger

MODEL = os.environ.get('EVAL_MODEL') or 'deepseek-flash'

@hydra.main(version_base='1.2', config_path='../hparams/Steer/experiment_hparams/steer_eval', config_name='steer_eval.yaml')
def main(top_cfg: DictConfig):
    print("Global Config:", top_cfg, "\n")

    top_cfg.exp = 'generation' if top_cfg.exp == 'test' else top_cfg.exp
    generate_vector = top_cfg.generate_vector
    generate_response = top_cfg.generate_response
    need_evaluate = top_cfg.evaluate
    method = top_cfg.method
    generation_file_path = None

    if generate_vector or generate_response:
        # Initialize and load
        loader = DatasetLoader()
        train_datasets = loader.load_file(dataset_name=top_cfg.dataset,split='train')
        eval_datasets = loader.load_file(dataset_name=top_cfg.dataset,split=top_cfg.exp)

        all_generation_results = []

        tmp_generation_file_path = f"{top_cfg.generation_output_dir}/tmp_generation_results_{top_cfg.exp}.json"
        os.makedirs(os.path.dirname(tmp_generation_file_path), exist_ok=True)
        raw_continue = top_cfg.continue_generation_results if 'continue_generation_results' in top_cfg else True
        if isinstance(raw_continue, str):
            continue_generation_results = raw_continue.strip().lower() in ("1", "true", "yes", "on")
        else:
            continue_generation_results = bool(raw_continue)

        if  continue_generation_results and os.path.exists(tmp_generation_file_path):
            print(f"Loading existing generation results from {tmp_generation_file_path}...")
            with open(tmp_generation_file_path, "r", encoding="utf-8") as f:
                all_generation_results = json.load(f)
            for result in all_generation_results:
                print(f"{color.RED}Loaded results for concept {result['concept_id']}{color.END}")
                if result["concept_id"] in eval_datasets and result["concept_id"] in train_datasets:
                    print(f"{color.BLUE}remove data from train/eval datasets: {result['concept_id']}{color.END}")
                    train_datasets.pop(result["concept_id"])
                    eval_datasets.pop(result["concept_id"])
            print(f"{color.RED}Continuing generation for remaining {len(train_datasets)} concepts...{color.END}")

        if generate_vector and method not in ("prompt", "vanilla"): 
            vector_generator = BaseVectorGenerator(top_cfg)
            print(f"{color.GREEN}Vector Generator Hparams:{color.END}\n", vector_generator.hparams_dict)
        if generate_response :
            vector_applier = BaseVectorApplier(top_cfg)
            print(f"{color.GREEN}Vector Applier Hparams:{color.END}\n", vector_applier.hparams_dict)
            if top_cfg.best_multip_path != 'None':
                print(f"{color.BLUE}Using best multipliers from: {top_cfg.best_multip_path}{color.END}")
                best_multipliers = json.loads(  open( top_cfg.best_multip_path, "r", encoding="utf-8").read()  )
                print(f"{color.BLUE}Best Multipliers:{color.END}\n", best_multipliers)
            else:
                best_multipliers = None
        vectors = None
        loaded_model = None
        decode_logger = None
        for i, concept_train_data in train_datasets.items():
            if generate_vector:
                if method == "vanilla":
                    print(f"{color.BLUE}Skipping vector generation for vanilla concept {i}{color.END}")
                elif method == "prompt":
                    print(f"{color.BLUE}Processing concept {i} with {len(concept_train_data)} items{color.END}")
                    vector_path = f"{top_cfg.steer_vector_output_dirs[0]}/steer_eval_concept_{i}/{method}/layer_{top_cfg.layers[0]}.json"
                    if os.path.exists(vector_path) :
                        print(f"{color.RED}Vectors already exist at {vector_path}, skipping generation.{color.END}")
                    else:
                        generated_prompt = get_prompt(concept_train_data, n_shots=-1)
                        print(f"Generated prompt for concept {i}: {generated_prompt}")
                        os.makedirs( os.path.dirname(vector_path) , exist_ok=True)
                        with open( vector_path , "w", encoding="utf-8") as f:
                            json.dump( { 'prompt': generated_prompt } , f, indent=2, ensure_ascii=False)
                else:
                    print(f"{color.BLUE}Processing concept {i} with {len(concept_train_data)} items{color.END}")
                    train_dataset_for_concept = {
                        f'steer_eval_concept_{i}': concept_train_data
                    }
                    if method == "gate_steer":
                        vector_path = f"{top_cfg.steer_vector_output_dirs[0]}/steer_eval_concept_{i}/caa_vector/layer_{top_cfg.layers[0]}.pt"
                    else:
                        vector_path = f"{top_cfg.steer_vector_output_dirs[0]}/steer_eval_concept_{i}/{method}/layer_{top_cfg.layers[0]}.pt"
                    if os.path.exists(vector_path) :
                        print(f"{color.RED}Vectors already exist at {vector_path}, skipping generation.{color.END}")
                    else:
                        if loaded_model is None:
                            import torch
                            from steer.models.get_model import get_model
                            hparams_for_model = next(iter(vector_generator.hparams_dict.values()))
                            loaded_model, _ = get_model(hparams_for_model)
                        vectors = vector_generator.generate_vectors(
                            train_dataset_for_concept, model=loaded_model
                        )[f'steer_eval_concept_{i}']
                        print(f"Generated vectors for concept {i}: {vectors}")
                    
            if generate_response:
                print(f"{color.BLUE}Generating responses for concept {i}...{color.END}")
                if method == "gate_steer":
                    vector_applier.hparams_dict[method].steer_vector_load_dir = f"{top_cfg.steer_vector_output_dirs[0]}/steer_eval_concept_{i}/caa_vector"
                    vector_applier.hparams_dict[method].train_dataset = concept_train_data
                
                if method == "prompt":
                    with open(f"{top_cfg.steer_vector_output_dirs[0]}/steer_eval_concept_{i}/prompt/layer_{top_cfg.layers[0]}.json", "r", encoding="utf-8") as f:
                        prompt_data = json.load(f)
                    n_shots = top_cfg.multipliers[0]
                    print(f"{color.BLUE}Processing concept {i} generating prompt with {n_shots} shots...{color.END}")
                    vector_applier.hparams_dict['prompt'].prompt = get_prompt(concept_train_data, 
                                                                              n_shots=n_shots,
                                                                              orig_prompt = prompt_data['prompt'])
                    print(f"{color.YELLOW}{vector_applier.hparams_dict['prompt'].prompt}{color.END}")
                    vector_applier.apply_vectors()  
                elif method == "vanilla":
                    vector_applier.apply_vectors()
                elif generate_vector and vectors is not None:
                    vector_applier.apply_vectors(vectors)  
                else:
                    if method == "caa":
                        if top_cfg.use_pca:
                            vector_applier.hparams_dict[method].steer_vector_load_dir = f"{top_cfg.steer_vector_output_dirs[0]}/steer_eval_concept_{i}/pca_vector"
                        else:
                            vector_applier.hparams_dict[method].steer_vector_load_dir = f"{top_cfg.steer_vector_output_dirs[0]}/steer_eval_concept_{i}/caa_vector"
                    elif method == "gate_steer":
                        vector_applier.hparams_dict[method].steer_vector_load_dir = f"{top_cfg.steer_vector_output_dirs[0]}/steer_eval_concept_{i}/caa_vector"
                        vector_applier.hparams_dict[method].train_dataset = concept_train_data
                    elif method == "reps_vector":
                        vector_applier.hparams_dict[method].steer_vector_load_dir = f"{top_cfg.steer_vector_output_dirs[0]}/steer_eval_concept_{i}/reps_vector"
                    elif method == "reps":
                        vector_applier.hparams_dict["reps"].steer_vector_load_dir = f"{top_cfg.steer_vector_output_dirs[0]}/steer_eval_concept_{i}/reps_vector"
                    else:
                        raise ValueError(f"Unknown method: {method}")
                    
                    if best_multipliers is not None:
                        vector_applier.hparams_dict[method].multipliers=[ int(best_multipliers[i]) ] 
                    print(f"{color.BLUE}{vector_applier.hparams_dict[method]}{color.END}") 
                    vector_applier.apply_vectors()
                eval_data = eval_datasets[i]
                if decode_logger is None:
                    decode_logger = maybe_make_logger(top_cfg, vector_applier)
                if decode_logger is not None and decode_logger.handle is None and vector_applier.model is not None:
                    if decode_logger.attach(vector_applier.model):
                        vector_applier.decode_logger = decode_logger
                    else:
                        decode_logger = None
                # Generate results using the vector applier
                generated_results = vector_applier.generate(
                {
                    'steer_eval_eval': eval_data
                },
                save_results=False
                )
                if decode_logger is not None:
                    decode_logger.add_concept(
                        i,
                        concept_train_data[0]['concept'],
                        list(getattr(vector_applier, "last_decode_samples", []) or []),
                    )
                
                save_data = {
                    'concept_id': i,
                    'concept_name': concept_train_data[0]['concept'],
                    'llm_description': concept_train_data[0]['concept_description'],
                    'generation_prompt': vector_applier.model.prompt if hasattr(vector_applier.model, 'prompt') else None,
                    'generated_results': generated_results
                }
                all_generation_results.append(save_data)
                
                vector_applier.model.reset_all()
                
                with open(tmp_generation_file_path, "w", encoding="utf-8") as f:
                    json.dump(all_generation_results, f, indent=2, ensure_ascii=False)
        if loaded_model is not None:
            import torch
            loaded_model.model.to("cpu")
            del loaded_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if generate_response:                
            print("Saving all generation results to file...")
            generation_file_path = f"{top_cfg.generation_output_dir}/all_generation_results_{top_cfg.exp}.json"
            os.makedirs(os.path.dirname(generation_file_path), exist_ok=True)
            with open(generation_file_path, "w", encoding="utf-8") as f:
                json.dump(all_generation_results, f, indent=2, ensure_ascii=False)
        
            print(f"All generate results saved to files: {generation_file_path}")
            if decode_logger is not None:
                decode_logger.save()
                decode_logger.detach()
                vector_applier.decode_logger = None
    
    #########################################################

    eval_model = os.environ.get('EVAL_MODEL') or MODEL
    eval_suffix = 'valid' if top_cfg.exp == 'valid' else ''
    score = evaluate_steer_eval_parallel if eval_parallel_enabled() else evaluate_steer_eval
    if need_evaluate :
        score(
            eval_model,
            top_cfg.generation_output_dir,
            suffix=eval_suffix,
            generation_file=generation_file_path,
        )

    if top_cfg.generate_orig_output:
        process_orig(top_cfg.generation_output_dir)
        base_save_path = top_cfg.generation_output_dir.rsplit('/', 1)[0] + '/base'
        if need_evaluate :
            score(eval_model, base_save_path)


if __name__ == '__main__':
    main()
