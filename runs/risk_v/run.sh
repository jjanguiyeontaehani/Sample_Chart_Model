PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
COMMON="--forecasters ewma har hgb ens --families vt vt15 vt_default --boot 2000"
$PY -m model.risk backtest $COMMON --out runs/risk_v/base > runs/risk_v_base.log 2>&1
$PY -m model.risk backtest $COMMON --select calmar --out runs/risk_v/calmar > runs/risk_v_calmar.log 2>&1
$PY -m model.risk backtest $COMMON --select mdd --out runs/risk_v/mdd > runs/risk_v_mdd.log 2>&1
$PY -m model.risk backtest $COMMON --cash-rate 0.03 --borrow-rate 0.05 --out runs/risk_v/carry > runs/risk_v_carry.log 2>&1
$PY -m model.risk backtest $COMMON --rebalance bar --out runs/risk_v/bar > runs/risk_v_bar.log 2>&1
