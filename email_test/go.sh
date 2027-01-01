cd /mnt/project-files/thesis/article_C/email_test; grep -v locked LOCK.txt | sha256sum -c --quiet || exit 1
python3 data.py test 2027 > data.log
for v in real shuf; do for k in 1 2 3 4 5; do echo $v $k; done; done | xargs -P 3 -L 1 sh -c 'python3 tgn.py tgn $0 $1 /root/em/runs/test_$0_$1.npz 6 /root/em/test.npz > /root/em/runs/$0_$1.log 2>&1'
sha256sum /root/em/runs/test_* > SCORES_LOCK.txt; python3 evale.py > RESULT.txt 2>&1; touch /root/em/DONE
