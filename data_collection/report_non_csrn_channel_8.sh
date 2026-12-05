#!/bin/bash
while :
do
	sniff=$(/System/Library/PrivateFrameworks/Apple80211.framework/Versions/Current/Resources/airport -s | grep -v csrn | cut -f6 -d: | cut -f4 -d ' ' | cut -f1 -d, | grep 2 | grep -v 52)
	echo $sniff
	echo looking for other 2 channel
done