"""Explicit placeholder generator; imports do not write or change plot settings."""
import argparse
from pathlib import Path
import sys

if __name__ == '__main__' and __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.paths import PATHS,resolve_path

OUT_DIR=PATHS.figures
FIGURES={
    'fig09_use_case_diagram.png':'Figure 9: OOSE Use Case Diagram\n(ECX Platform — UC-01 to UC-08)',
    'fig10_architecture_diagram.png':'Figure 10: 3-Tier Layered Software Architecture\n(Presentation | Domain Logic | Data Persistence)',
    'fig11_deployment_diagram.png':'Figure 11: UML Deployment Diagram\n(Streamlit Application)',
    'fig12_package_diagram.png':'Figure 12: UML Package Diagram\n(src.data_preprocessing | src.feature_engineering\nsrc.models | src.simulation | app)',
    'fig13_class_diagram.png':'Figure 13: Domain Analysis Class Diagram\n(CommodityContract, ECXTradingSimulator, Position, TradeRecord)',
    'fig14_sequence_ml_forecast.png':'Figure 14: Sequence Diagram — Real-Time ML Price Forecasting',
    'fig15_sequence_order_execution.png':'Figure 15: Sequence Diagram — Simulated Order Execution & Fee Accounting',
    'fig16_flowchart_symbol_parsing.png':'Figure 16: Flowchart — ECX Contract Symbol Decomposition & Origin Normalization',
    'fig17_flowchart_ml_pipeline.png':'Figure 17: Flowchart — Stationary Relative-Return ML Pipeline',
}


def _png_1x1():
    import struct,zlib
    def chunk(tag,data):
        return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data)&0xFFFFFFFF)
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',1,1,8,2,0,0,0))
        +chunk(b'IDAT',zlib.compress(b'\x00\x0B\x0E\x11'))+chunk(b'IEND',b''))


def generate_placeholders(output_dir=None):
    folder=resolve_path(output_dir,default=OUT_DIR)
    folder.mkdir(parents=True,exist_ok=True)
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.patches import FancyBboxPatch
    except ImportError:
        Figure=None
    written=[]
    for name,label in FIGURES.items():
        output=folder/name
        if output.exists():
            print(f'  Exists: {output}')
            continue
        if Figure is None:
            output.write_bytes(_png_1x1())
            print(f'  Created (1px fallback): {output}')
        else:
            fig=Figure(figsize=(10,7));FigureCanvasAgg(fig)
            ax=fig.subplots();fig.patch.set_facecolor('#0B0E11');ax.set_facecolor('#161A1E')
            ax.text(.5,.55,label,transform=ax.transAxes,ha='center',va='center',fontsize=14,
                color='#EAECEF',fontfamily='monospace',wrap=True,multialignment='center')
            ax.text(.5,.25,'[Placeholder — final diagram to be inserted by the documentation team]',
                transform=ax.transAxes,ha='center',va='center',fontsize=9,color='#9BA3B0',style='italic')
            ax.add_patch(FancyBboxPatch((.05,.1),.9,.8,boxstyle='round,pad=0.02',linewidth=1.5,
                edgecolor='#00C087',facecolor='none',transform=ax.transAxes))
            ax.axis('off');fig.tight_layout()
            fig.savefig(output,dpi=100,bbox_inches='tight',facecolor=fig.get_facecolor())
            print(f'  Created: {output}')
        written.append(output)
    print('Done.')
    return written


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT_DIR)
    generate_placeholders(parser.parse_args().output_dir)


if __name__=='__main__':main()
