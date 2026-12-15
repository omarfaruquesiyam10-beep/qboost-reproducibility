set -e
mkdir -p logs
python g1.py  > logs/g1.log  2>&1 &
python g1d.py > logs/g1d.log 2>&1 &
python s3.py  > logs/s3.log  2>&1 &
for f in 0 1 2 3 4; do python pool.py $f > logs/pool_$f.log 2>&1 & done
wait
for f in 0 1 2 3 4; do
  python arms.py $f 30          > logs/arms_$f.log  2>&1 &
  python scip_arm.py $f 20 60   > logs/scip_$f.log  2>&1 &
  python s8.py wine  $f         > logs/wine_$f.log  2>&1 &
  python s8.py synth $f         > logs/synth_$f.log 2>&1 &
done
wait
python s7.py > logs/s7.log 2>&1
echo ALL DONE
