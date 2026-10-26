"""Export all completed formal 0925 serving measurements into a five-column workbook."""

from collections import defaultdict
import json
import math
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.table import Table, TableStyleInfo

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/'drafts/0925/datas'
OUTPUT=ROOT/'docx/cite/2026-09-25_serving_results.xlsx'
HEADERS=['系统','req/s','TTFT P50 (ms)','TTFT P99 (ms)','SLO goodput (req/s)']
LABELS={'sglang':'SGLang','state_only':'SPC-style State-only','deferix':'Deferix'}
ORDER={'sglang':0,'state_only':1,'deferix':2}


def main():
    groups=defaultdict(list)
    for path in sorted(DATA.glob('**/runs/rate*/*/result.json')):
        result=json.loads(path.read_text())
        if result.get('status')!='completed' or result.get('contract',{}).get('smoke'):
            continue
        scope=path.parents[3]
        manifests=[p for p in (scope/'quality_comb_workload.json',scope/'toolbench_workload.json') if p.exists()]
        assert len(manifests)==1, path
        workload=json.loads(manifests[0].read_text())['contract']
        contract=result['contract']
        assert contract['workload_sha256']==workload['tokens_sha256'], path
        assert contract['client_ttft'] and result['summary']['requests']==1024
        model=contract['model']
        historical='suffix_unbounded_superseded' in path.parts
        variant='quality_unbounded_history' if historical else workload['name']
        summary=result['summary']
        values=[LABELS[result['system']],contract['rate'],summary['ttft_p50_ms'],
                summary['ttft_p99_ms'],summary['goodput_requests_per_s']]
        assert all(isinstance(x,(int,float)) and math.isfinite(x) for x in values[1:])
        groups[(model,variant)].append(dict(values=values,source=path,
            system=result['system'],tp=contract['tp'],historical=historical))
    sheet_names={
        ('Qwen3.5-35B-A3B','quality-comb'):'35B_quality-comb_后缀64',
        ('Qwen3.5-35B-A3B','toolbench-native'):'35B_ToolBench',
        ('Qwen3.5-9B','toolbench-native'):'9B_ToolBench',
        ('Qwen3.5-35B-A3B','quality_unbounded_history'):'历史_35B_quality未截断',
    }
    assert set(groups)==set(sheet_names), set(groups)
    workbook=Workbook()
    workbook.remove(workbook.active)
    workbook.properties.title='Serving measurements: all completed models and workloads'
    workbook.properties.description='Measured client TTFT; SLO 500ms; one cold run per point. Historical unbounded suffix results are separate.'
    expected={}
    for index,(key,name) in enumerate(sheet_names.items(),start=1):
        rows=sorted(groups[key],key=lambda row:(row['values'][1],ORDER[row['system']]))
        ws=workbook.create_sheet(name)
        ws.append(HEADERS)
        ws.freeze_panes='A2'
        ws.sheet_view.showGridLines=False
        ws.sheet_properties.pageSetUpPr.fitToPage=True
        ws.page_setup.orientation='landscape'
        ws.page_setup.paperSize=ws.PAPERSIZE_A4
        ws.page_setup.fitToWidth=1
        ws.page_setup.fitToHeight=1
        ws.print_title_rows='1:1'
        ws.oddHeader.center.text=f'{key[0]} / {name} / TP4'
        ws.oddFooter.center.text='Page &P of &N'
        ws.sheet_properties.tabColor='888888' if rows[0]['historical'] else '24756D'
        for cell in ws[1]:
            cell.font=Font(name='Calibri',size=11,bold=True,color='FFFFFF')
            cell.fill=PatternFill('solid',fgColor='264B48')
            cell.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
        ws.row_dimensions[1].height=32
        widths={'A':27,'B':12,'C':21,'D':21,'E':26}
        for column,width in widths.items():
            ws.column_dimensions[column].width=width
        ws['A1'].comment=Comment(
            f'Model: {key[0]}; workload: {key[1]}; TP4. Each row: 1024 requests, one measured run. '
            'All available rates are included; missing points are omitted. '
            'SGLang has 18 shared active/tracking/cache slots; State-only has 18 persistent State equivalents and separate active slots. '
            'Output-token discrepancies are retained in source JSON; these data are not an equivalence certification.', 'Measurement source')
        ws['E1'].comment=Comment('SLO: client streaming TTFT <= 500 ms. Goodput = successful SLO requests / actual completion window. It may slightly exceed the nominal Poisson rate.', 'Metric definition')
        for number,row in enumerate(rows,start=2):
            ws.append(row['values'])
            for cell in ws[number]:
                cell.font=Font(name='Calibri',size=11)
                cell.alignment=Alignment(vertical='center',horizontal='left' if cell.column==1 else 'right')
            ws.cell(number,2).number_format='0'
            ws.cell(number,3).number_format='0.00'
            ws.cell(number,4).number_format='0.00'
            ws.cell(number,5).number_format='0.0000'
            note=f'Model: {key[0]}; TP{row["tp"]}; source: {row["source"]}'
            if row['historical']:
                note+='; superseded unbounded-ShareGPT-suffix workload; do not mix with capped suffix results.'
            if row['values'][1]==64:
                note+='; historical 64 req/s measurement, outside the current 4/8/16/32 plotting grid.'
            ws.cell(number,1).comment=Comment(note,'Measurement source')
            ws.row_dimensions[number].height=22
        table=Table(displayName=f'Measurements_{index}',ref=f'A1:E{len(rows)+1}')
        table.tableStyleInfo=TableStyleInfo(name='TableStyleMedium2',showRowStripes=True)
        ws.add_table(table)
        ws.print_area=f'A1:E{len(rows)+1}'
        expected[name]=[row['values'] for row in rows]
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    workbook.save(OUTPUT)
    reopened=load_workbook(OUTPUT,data_only=True)
    assert reopened.sheetnames==list(expected)
    for name,values in expected.items():
        ws=reopened[name]
        assert ws.max_column==5 and list(next(ws.values))==HEADERS
        actual=list(ws.values)[1:]
        assert len(actual)==len(values)
        for left,right in zip(actual,values):
            assert left[0]==right[0]
            assert all(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12) for a,b in zip(left[1:],right[1:]))
    print(json.dumps(dict(output=str(OUTPUT),rows=sum(map(len,expected.values())),
                         sheets={name:len(rows) for name,rows in expected.items()},
                         validation='Reopened workbook matches all source numerical values'),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
