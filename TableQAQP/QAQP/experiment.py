import os
import sys
import argparse
import copy
import urllib.request
import zipfile
import tempfile
import shutil
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
AUTOPREP_ROOT = os.path.join(PROJECT_ROOT, 'AutoPrep')
if AUTOPREP_ROOT not in sys.path:
    sys.path.insert(0, AUTOPREP_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from global_values import LLM_NAME, TMP_DIR
from src.dataset import TQADataset
from src.tools.utils import save_json
from src.tools.binder_utils.evaluator import Evaluator
from QAQP.qaqp import QAQP


def _prepare_wikitq_split(tsv_path, out_csv_path):
    rows = []
    with open(tsv_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            line = line.rstrip('\n')
            if not line:
                continue
            parts = line.split('\t', 3)
            if idx == 0 and parts[0] == 'id':
                continue
            if len(parts) < 4:
                continue
            rows.append({
                'id': parts[0],
                'question': parts[1],
                'table': parts[2],
                'answer': parts[3]
            })

    df = pd.DataFrame(rows, columns=['id', 'question', 'table', 'answer'])
    df.to_csv(out_csv_path, index=False)


class QAQPExperiment:
    def __init__(self, llm_name=LLM_NAME):
        self.llm_name = llm_name
        os.makedirs(f'{TMP_DIR}/outputs', exist_ok=True)

    def _ensure_wiki_qa_dataset(self):
        data_root = os.path.join(AUTOPREP_ROOT, 'data')
        target_dir = os.path.join(data_root, 'TQA', 'wiki_qa')
        need_files = ['train.csv', 'test_seen.csv', 'test_unseen.csv', 'table-metadata.tsv']
        if os.path.isdir(os.path.join(target_dir, 'csv')) and all(os.path.exists(os.path.join(target_dir, x)) for x in need_files):
            return target_dir + os.sep

        os.makedirs(target_dir, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp_dir:
            zip_path = os.path.join(tmp_dir, 'wikitq.zip')
            urllib.request.urlretrieve('https://github.com/ppasupat/WikiTableQuestions/archive/refs/heads/master.zip', zip_path)
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(tmp_dir)

            src_root = os.path.join(tmp_dir, 'WikiTableQuestions-master')
            shutil.copytree(os.path.join(src_root, 'csv'), os.path.join(target_dir, 'csv'), dirs_exist_ok=True)
            _prepare_wikitq_split(os.path.join(src_root, 'data', 'training.tsv'), os.path.join(target_dir, 'train.csv'))
            _prepare_wikitq_split(os.path.join(src_root, 'data', 'pristine-seen-tables.tsv'), os.path.join(target_dir, 'test_seen.csv'))
            _prepare_wikitq_split(os.path.join(src_root, 'data', 'pristine-unseen-tables.tsv'), os.path.join(target_dir, 'test_unseen.csv'))

            train = pd.read_csv(os.path.join(target_dir, 'train.csv'))
            seen = pd.read_csv(os.path.join(target_dir, 'test_seen.csv'))
            unseen = pd.read_csv(os.path.join(target_dir, 'test_unseen.csv'))
            context_ids = pd.concat([train['table'], seen['table'], unseen['table']]).drop_duplicates().reset_index(drop=True)
            meta = pd.DataFrame({'contextId': context_ids, 'title': ['No title'] * len(context_ids), 'caption': ['No caption'] * len(context_ids)})
            meta.to_csv(os.path.join(target_dir, 'table-metadata.tsv'), sep='\t', index=False)

        return target_dir + os.sep

    def run_quick_test(self, dataset_name='wiki_qa', split='test_unseen', sample_idx=0, allow_semantic=True):
        ds = TQADataset(dataset_name=dataset_name)
        if dataset_name == 'wiki_qa':
            ds.load_data(data_path=self._ensure_wiki_qa_dataset())
        else:
            ds.load_data()

        if split == 'train':
            datas = ds.train_data
        elif split == 'test_seen':
            datas = ds.test_seen_data
        elif split == 'test_unseen':
            datas = ds.test_unseen_data
        else:
            datas = ds.test_data

        if len(datas) == 0:
            raise ValueError(f'No data loaded for dataset={dataset_name}, split={split}')
        if sample_idx < 0 or sample_idx >= len(datas):
            raise ValueError(f'sample_idx={sample_idx} out of range, total={len(datas)}')

        data = datas[sample_idx]
        qaqp = QAQP(llm_name=self.llm_name, logger_root=f'{TMP_DIR}/qaqp_log', logger_file='qaqp_quick.log')
        answer = qaqp.process(copy.deepcopy(data))

        pred = answer if isinstance(answer, list) else str(answer)
        label = data.label
        pred_for_eval = pred.split('|') if isinstance(pred, str) else pred
        label_for_eval = label.split('|') if isinstance(label, str) else label

        evaluator = Evaluator()
        is_correct = evaluator.evaluate(
            pred_for_eval,
            label_for_eval,
            'wikitq',
            allow_semantic=allow_semantic,
            question=data.question
        )

        result = {
            'dataset': dataset_name,
            'split': split,
            'sample_idx': sample_idx,
            'id': data.id,
            'question': data.question,
            'label': data.label,
            'answer': answer,
            'is_correct': bool(is_correct)
        }

        output_path = f'{TMP_DIR}/outputs/qaqp_quick_result_{dataset_name}_{split}_{sample_idx}.json'
        save_json(result, output_path)

        print(f'dataset={dataset_name}, split={split}, sample_idx={sample_idx}, id={data.id}')
        print(f'question={data.question}')
        print(f'label={data.label}')
        print(f'answer={answer}')
        print(f'is_correct={is_correct}')
        print(f'result_saved={output_path}')

        return result

    def run_dataset_test(self, dataset_name='wiki_qa', split='test_unseen', start_idx=0, max_samples=-1, allow_semantic=True):
        ds = TQADataset(dataset_name=dataset_name)
        if dataset_name == 'wiki_qa':
            ds.load_data(data_path=self._ensure_wiki_qa_dataset())
        else:
            ds.load_data()

        if split == 'train':
            datas = ds.train_data
        elif split == 'test_seen':
            datas = ds.test_seen_data
        elif split == 'test_unseen':
            datas = ds.test_unseen_data
        else:
            datas = ds.test_data

        if len(datas) == 0:
            raise ValueError(f'No data loaded for dataset={dataset_name}, split={split}')
        if start_idx < 0 or start_idx >= len(datas):
            raise ValueError(f'start_idx={start_idx} out of range, total={len(datas)}')

        end_idx = len(datas) if max_samples is None or max_samples < 0 else min(len(datas), start_idx + max_samples)
        eval_datas = datas[start_idx:end_idx]
        if len(eval_datas) == 0:
            raise ValueError('No samples selected for evaluation.')

        evaluator = Evaluator()
        qaqp = QAQP(llm_name=self.llm_name, logger_root=f'{TMP_DIR}/qaqp_log', logger_file='qaqp_dataset.log')

        records = []
        correct = 0
        finished = 0
        for local_idx, data in enumerate(eval_datas):
            global_idx = start_idx + local_idx
            try:
                answer = qaqp.process(copy.deepcopy(data))
                pred = answer if isinstance(answer, list) else str(answer)
                label = data.label
                pred_for_eval = pred.split('|') if isinstance(pred, str) else pred
                label_for_eval = label.split('|') if isinstance(label, str) else label
                is_correct = evaluator.evaluate(
                    pred_for_eval,
                    label_for_eval,
                    'wikitq',
                    allow_semantic=allow_semantic,
                    question=data.question
                )
                is_correct = bool(is_correct)
                if is_correct:
                    correct += 1
                records.append({
                    'sample_idx': global_idx,
                    'id': data.id,
                    'question': data.question,
                    'label': data.label,
                    'answer': answer,
                    'is_correct': is_correct
                })
                finished += 1
                acc = correct / finished if finished > 0 else 0.0
                print(f'[{finished}/{len(eval_datas)}] idx={global_idx}, id={data.id}, correct={is_correct}, running_acc={acc:.4f}')
            except Exception as e:
                records.append({
                    'sample_idx': global_idx,
                    'id': data.id,
                    'question': data.question,
                    'label': data.label,
                    'answer': None,
                    'is_correct': False,
                    'error': str(e)
                })
                finished += 1
                acc = correct / finished if finished > 0 else 0.0
                print(f'[{finished}/{len(eval_datas)}] idx={global_idx}, id={data.id}, error={e}, running_acc={acc:.4f}')

        accuracy = correct / max(finished, 1)
        result = {
            'dataset': dataset_name,
            'split': split,
            'start_idx': start_idx,
            'end_idx': end_idx,
            'evaluated_samples': finished,
            'correct_samples': correct,
            'accuracy': accuracy,
            'allow_semantic': bool(allow_semantic),
            'records': records
        }

        output_path = f'{TMP_DIR}/outputs/qaqp_dataset_result_{dataset_name}_{split}_{start_idx}_{end_idx}.json'
        save_json(result, output_path)

        print(f'dataset={dataset_name}, split={split}, start_idx={start_idx}, end_idx={end_idx}')
        print(f'evaluated_samples={finished}, correct_samples={correct}, accuracy={accuracy:.6f}')
        print(f'result_saved={output_path}')
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=['quick', 'dataset'], default='quick')
    parser.add_argument('--dataset_name', type=str, default='wiki_qa')
    parser.add_argument('--split', type=str, default='test_unseen')
    parser.add_argument('--sample_idx', type=int, default=0)
    parser.add_argument('--start_idx', type=int, default=0)
    parser.add_argument('--max_samples', type=int, default=10)
    parser.add_argument('--llm_name', type=str, default=LLM_NAME)
    parser.add_argument('--allow_semantic', type=int, choices=[0, 1], default=1)
    args = parser.parse_args()

    exp = QAQPExperiment(llm_name=args.llm_name)
    if args.mode == 'quick':
        exp.run_quick_test(
            dataset_name=args.dataset_name,
            split=args.split,
            sample_idx=args.sample_idx,
            allow_semantic=bool(args.allow_semantic)
        )
    else:
        exp.run_dataset_test(
            dataset_name=args.dataset_name,
            split=args.split,
            start_idx=args.start_idx,
            max_samples=args.max_samples,
            allow_semantic=bool(args.allow_semantic)
        )
