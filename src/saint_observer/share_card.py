import zlib, base64, json, struct, math, os
from . import share_profile as SP

ANTON_LED_ATLAS_B85 = "c-rk<376Zp5&kQ!dZfpeo#7#o?w#KEeLCB1lCER7PVCxl)6{i;d&Of#95cXx03=GWo}Yye(2@iO7|aR2+&q2s;@yWgPj8>y+`hlL2L)8S=4$iK+s|(wKl<SI=Gl`EZ=O7O@cj10=3ZGBmG&vGHv9JH`<Cu%^WNi+o<7`{Uv56Jxp#kCl+D%s&E_h@zw7I(%_oO@Ahi3NK>yh{0Pa6)_`Z7{>2sOCC%^k%zqQ$S8?mVOLqGK!w7U%dA%nm|AV4r9a3SqkKDMZ*(x-YN)kU*Iok-TNT@@O^Ml7v>xnimvE6`Jc>PJ?g-sEml=oRW;2rJZU>T_~Ig|a#hKL{X0NJUTkPxrJhiwawV_Qua=GV^d65@leiVdWrDtAD1V&NtNi&X{_P87nhYV*&?=`h8LGRMb?Xx_`KhY$SbDP$~GCJq63Qz}?PTy`Bl64y-kJFwZ_?<nL;iG#{#wY6h(tmNuim*_b6<v$?BGI~1U+*<@tOWtHE6wG@<VgTD8ner>fG4ns~iYqaK@(ccWhW;A!$138Qp0>&)!G=sUItPj0}{L3I^bH5@#+w;__XtyR$1#Rau)*Qh&l^x35u{;<Z*t{RjKu!MIQ&yX=K<u#|e8*%Dw;-^#77exw#PzKEfwEi<<IPYn8299TV^7|u*g+L3${&PM?OP&RAN#xS_2>4z-W9v;Jf-K!G7tMqka^>tiMZ|(8YMuxZ#wf+*`QMDhwJmyaLubupa0rSW^cX95^B;C+I>6p*BB&yxV|uoq0sDXJ<*5sODhORG;h)erbTH57K1beSL-U{)em=YKFcNOiC^3ksVnMTr_xCM-D%6lmPVARZOJV2*Ev#O`jNgGtVI=+>K3!sZ?Cn8`!=_jFYSBX7G>9%d(3)D$nA1?<Y(!}s~BbpboE8d5~(2a<$kMxq6K}c(A0TN)t3RF0E&RUcd!5`fO4SCLm2=P(0pDBdOE<U<q&oU!{9+`Ar2{C>4qsln#P#(#t5vI1jyNwSS=0)fhU=kg99^eQITL(!kR@x4s;exar&H!=79N&{a}`1YXvwBUZw#fZ9f%b!z?Ppl#$ibKexq!H26ZG#eu|8YlB)VRU%dhp{$U^5^|ZAHpWKI{@!){09F`k;33D0Vui@q0vD0D_L0{d9t^`6j!iR#2ixRXj5Yhcu1cG#wFoccHYrzc<0P+qHp;Q>6(PLh5WpR1SDMP~#5h8*S?B8A=HGk6hs#ZVpvWJx_hVu?6%xy-3CX+T$m{gchC_1M=#cX(Q(k9UT%ujYjJL)RodggG2+N?@MeTQBw`)}-VabFS^8Xx)B&1rPN%?Pg1pb>&_i^w$nQlR_4UF7wSIvL#4Mxbi-li}@CNUBwybf!G{L0YlrkbrIhrwB1(0K%12)-bC3ZUr;dO>`zen`GL7>pV%=wYeNget20tYwHY*T<}AC>}}05oy<&E6TR~7<+xnzF7vNuN~VJ67JYol`G`ynI|9IxqG#MF;xRFrVcxcfT%V9jJPiG4A~~%H>MrCY|g>5uLg&?t&=E=k3vFBR{L*a&yI=4??Z8Nd&f8XfYGXenhzMY!uOE!vLV_^fo9&Zf^d-zwa|n8GzXd0aJb5B=u*sFM!2MD5IK}h!xqy3t8DOe&>Sm0-c_5z2#jCSo(zaqlVQ!&jr7zcG3|L&gEZcfZ|LXvx5jv)uCB<icA5cL{D6aS1c*Y2!ua_JD+rjGIG{(!6Vb-;R)IH13aSxwmRSd+xdm2-l0oW5u=Ft?0t)jI+|QhnfZrYoxUFkCvxKs0(Mymwab_SWZJT9b-g!kDA{qBkWGV?k!S76RV1p5B5M>lJvi;5z2D8}QYw){ctW>wNW2NXP3Iz+|kxp~dm?wyjmHOUDhi%oJmJX*M`WO&Thwo2fVTH%olft(1Y}-s;slv2+YubWl15d)yelYGy6>#ppxc)AOiQJ5*>;ex{?nyr!qn7J(jVB?*o}9os41P3np1RtydDbDW=95Eru5>~u*6x_>?_|>Ok4FkNUCD(B`GVSL3_QjKn8?MJVvu0h{Xv35#s^p{adNBZPeu`~>1Yw{V+xKhD*v>nLszujmbOkSw^Zzil3JA3V%A#l*MfFdfWH<4Ye^~ZxV5yb;jNY0ffLmBlksPxv{|;S1ti8^fcc<Pyi5p_+TC(Un?Ij4zHN7AR>)OA-e~2wLP8?B>ld8d<+4JGP4F0_O2;}}xMvQuLFa%e*WfQFJMy*>tU)0K;q@AHB#J1ykI7Vnd2CO?Uro+9XmfZ1Fvb(Ge3iK;(h6Y8HTdi4oHy7y9O4jlbekIrPI99HZ}{DrO=2Sg@N;;1o%V+e-nidP3Tkcna+v%oIdCPXUmS>4P=7o5wJX*Dec>C@sRYVY3+Z>0K#4?P0=ffSf~7zSXXGFs{SzKn<d1fuAuNDgrc%1i?Dstd+oEf0)<%Syt%0&F(}ZJ8xbd~PxE5VGK6KzMoj@b5g;UmoRtth!J7eycHljaF76xb*Z3v|JmnN7HSsoCytRn&-{ZWf3)VOno8vb!Sq`U)UHw1!#EMw}x$Nel}%&;693iv5tG7A1_igT)3`j~l2>JTF%NtZ{aL4!gxA@ta5J>Ql=M7{ux2sI%Lv11>2eBk{dN2k_e(fF(xJ0{|?iryY0n_@P+S>Y}A7&P>_^g^SqY}0@r05#2hfLcUe0B#^S{Vh%%yryS0p=#^JGd%msUG(-C{j>Vd4&6E@l<b};P96ay&gPa$M{d&@q_+(w-iU98BVu>;I!}l_k1{2MXytyO|1z?j?J&}&4rry~9zQ8}O{IRk-X1wi+hJ<f5}ozqUgGw?rN`Kw!W|tD2n?8twY)P${_ZOFn66m7EQ>kcxg*&zNk`$aU9*orN&MZrBYC0glJEV;jpL6<CX0wZhvn&FkU%HzDfm}cu$02h!eMa0Q&I{ZDSyDjV!6>s$zpG(HCW>6*5Go2dUGuzmL#THgQ<L54~Ex{)T#g;`kEFLobJN@#YsyG#KQN+8DCf2tD534KP^ytc;o7X2FLT;0W74_s{Gy#({KqLgb<>cx2)yxa3ZhcXxG;=<I!;PoQ+50*>mkd36`X4oqa0V-v%BJqrXufZ03l!kn`ZyQ9!ydAAzNxJ@@xXaA|jr+^k3(n!6O1yA_(NCCc3j&eihvFW^M3gzNnAu+F#GXs0cn&uk7`rQSk6B=7f!ctKH?C7&jht5%&)NO-q75rGzT=>1|@deH0IlcY&~Flqi>lUQ%0Vx&C5<E~h8xG0#?Z}ViLU|n67_3hNQo8zTPJ$0JLV{wG417~g?U-VXsyX#3+Nv{a>4}ozt!hdyn##NzdPGnpSvRZQs^x5DVFY6}OH}3ThE2%W<Tsx=o;_>N6`uP+^(roi?X0g6rYgYO)q0o9qf;06gcg99OGxm!ix&hVW(&qRXZ^;TdVoK8M<tgzm*VbMJFEV5Q({(CVv;cm|LiAc(Z~q#3R!L^LM?lP*qXh08B}|irlsxu5M^e&<V^Wg-4g!z*oS@QSGx1cCX-A$)46LN``=TnrQ3;`yn%KX*670B`%yjSP+rKA{QRip*#(Y`4$|2i2_VN$f98W{gMG43dcH0y1qvNoA%**l(u?Bz}_C+ioGO&Egm%<6&ZVLWq%)uzzE&VF`KtK!I{sY%!i4w9L3{iTAJ98xPSb_vO7%vCa8nz{&T3Z3L>hw~3mZ_}HHhXj++kJ^LF%DqQB&TZq-~C88#cn)JYptI2q@MS_*RRI;rN4_po$jP5BPTuW)lAUPKHnqP^PsB?+MBD~rknpwM@3a#mUyf*@mz!6=ZS}+U(R?i&a9+A$HdpyuU`EhOm}NE"
GEIST_MONO_ATLAS_B85 = "c-ri}347wmvL^gjh5|DNnmdx%54+gSj@iu2u-F(di;cmolKJglM&u&ls_s+0ob&a)bL*a`Zm9t&m6;LoM#LMD+PC%b+dsVCU%nllU#7E<?YDnu-+Yn;|8KN?A|LsF`8FEwzx_k;|A$xdE97#zJgsN=#sBf`AOBnWh5p~SZ~ym~Zx-?&Wa$^#`-}e<kNnHG^+@im^wMR2Ox&++FF$)3&fNBIChBdhr02qNXSdtcj@eOZS=7DZ!%$*>Jd$47roR5AX)uug^Noxo00WUdzsUYyzUh^>%#l1niw>0sn}>Wgd6e@0dQ>mRK0Nr#Mdfp_(zLq0?<wTuxvn0HE4>gHHze72@~wONWwq{o)^~V=LD-Y)lN;20^akb0W`j4#b<61&Pa(T%;0-jbH@A`-9IY@cD;bpnqf$ILKkyn}y*zHk78O^#M6TqicCpl^da)4QlFM$=eHq!y!%OR=OHyF)M!uo8;XPuKd<sP+X;h&TB3CQHp`;GuKD_K*wtgQO#tVKL(#syd+a3-jMp8L<dgRj;8hV}fw+y@7?4#z%oNouFOEMsLuvNWp`_AtZ#W(Ib^1Ef?#p|6u7JBfEw4QUkSM>7b1dsH~!{&K*(1T^IAxTQv+Pj>S-G0vzA!D{q$X9&3s4o>f=6%OROYu$L`yJmzElrF^4wdK4#kd^F!P_yvRAW+YtvkhgbjbaJhwP~Sd>|8M-AZ!i#>OTL{#4?YwdCoQN_ds5rY|KrVRQlZ(*#Z!%wt{mq?Qq!Fml-nCG43)P}^Mk7jnP$i2S#CX17Z2{6tE~lG<=dL$IP=iLR(5rL3K^B>wo+%O-1F>ZO6?5?5JGYj`AMPbbv*Bm4B$Y7g9aZYnQuF=NZ1x5=G7?GStQ!YC~TN3VT$nGfsU>G(NTJ3a0tvKD7qudEXl^2owbFPBOoz1SGK$Ris8J>3m^hI`LeBaa+>YTMw*u^uUNA5LXI^lAMh8^=e+GMk5sj(96dc3hCYhq79@?NXyYry~t%v1+4tSv%@@*_zk<WXF{X5z}R*y~6j9g7>c*7`?=1$Pq|RVMPOM3K|6kF30qWY;rG5iJyH~pS#KKAAIDVPI4Y6cA`3)HNBilg>hmN>TI0W{YzIJCRWuePh|@cAFEF8GLGrRy0hHxIUl{`X4AAL6{_CwHmgh|DZC0SYQ0i8TJ@g;K}FwclK=c<AqpYfBC-+go8}oexz~|>!OLiIHz6<co~)5e@072lwKzyktb2aBGHn4ivEq-ISlCfFphQtg5GAU>mYP0B-%qv905<dzB?r|R`F=GJuG=zJcykNRH3(c(FMixFK#z2G%VS4bR3aH^qTYBUdHojb6AiF;N`4nv4!M(1$cjvzI6n8~`7}sY^P?P0U6zRaa6IVTWD^N>)OPw(fn{GW%&bqw4T`JA=M?u#?{f3toIJ?EI1FQnBhaPi+YsF^vB)r?mv6UavRbPde}&vitM8qkD1;yJm&9!%+1eeAY4L<_AM>VZN*2$PLcj7lV%LGeg4|gP4o-n;A9hFZwk0>on!m1R@cBabN5@)m=WgHQ_s>U1w@$wNF5@rcej@9IeHzy*LAxf&6FuymJ|#Y-?KViH-8-N7(nnhsR_g*g*FEq(z5B>UdUg?oFbILh>w%_-=#_f^vvwNo51#qdE|EKTE@YafL@#YeGMVQ-ndk5l)<}8Ovwi!+`BZ#*?_EyOM#jF2&b3xBbjN0+I;`l~`X(seTj}1_!fn_acDgr|Ux*?0c)7ZfLVnrUOJkQ?auQV-SfTO(>2VTURKSV#F-7raiQ$*&r$mF=@W*6%o{REbT0xaAd9$fHnaTXhWe?wbpNP)Y;AbP1>O*<$gY{K>%v=QqoAc?e)uYo1)=T?1`O11_^{m3flEhYSFGNDEWxTyT+}J!2*-9Pg$k%T#ALKI2wg54^A>&hWy;~4%*5UJ_*b-a}aI*|R{QPZxsn<a&?C|eTUn<$}>*?3qdt$sFLVC$Ri0PrvbV@I;M&vH9r4CVt%|Swa=}n5Oho>2;FQs&6nUlXxYt*bbpq)Jt>?YKy2cA1l>6y!eMvQ0&H+mB^*C(+yZmO?}rNG|OirBSMEBu~SrS#4_U5|W&oOUw|*QMuZU`n=Bh^UcGZ}ssy&bx`=q|ba&&?x(Naxs$L;pIk3w1_}>$ItK}Yxc2x-hnL&Hg0{A#@-zE$^V3Xf=a~4;g2OsEb_zwx@$mGsMP^)?D*9W;4ZfmL@5BGJVCnK6!)dQC3ds!{{UHjabLPkvPJxk5-fdrQAy;R<Xd+Z)Es036=7xyJ__9`aTo5p0Ze?HSZR9*KtPU7D8UJ2KKyZ*bAUf`l-gmr5~hm8eR+6}q3R}<YpubC#P!cG+(C9A+Gb(|n@JdLiE1oZIeZY2xLyV<v<Ga2%D1p2?N*`X3GA_#eK5Hs8In3pa#U`KxRZ_BJB3khiRy`=l~U>MAP;GhnVb^KkSIOjZ;5CxVIm!5BK<g#UYtlz*roWG2vk2Bbn6h=7{J}abO5k}!&=w32kjB!81JEVHCoAv;Kd}9l6C4QJJ@cM-Uq%H_KbQnW|~d7b3Zt-ML>sdDGC|YZtz{&dfC3}qd6d=(j5@fq=p!1%7>~{xzk7T#Uh}ypTVz?-7`ATslr(Y#j&XL%SW=FXPHe^?{cBPh5aEF?2jiZu9a6$14W90T_P%YQ%^!2-wf&G;(%Ufj(d751~p-Von(T&2=@sRLl`DUH?Yj_@ZOW~)~D^`AIoaJc6$CGayeN_XoOnfUFs2s=)T-p=WN)$lhYG+79D6~K($Ai0;+^n+;=~6JbvS^`Tl{R+|JW3QC{tF`iT(vZPY~NCGU~UZMWmis?Bgh4W)_B(qLJ_sKB#cG9hPzr&`shCx7uiOFr5E41gOTgPdhE;6fa#@c&WEK(_o-$bg!Bi!nSx=aT^tHDm&;zyD`VHStc~qVVFI6yE}-moHm9560zSF)E5nH31rA$`ze6@vk1__dg3fbsNqbHif@X@6{6`-Yd~~-+sK9BY8hmruRL0y>hMfU}f^`D>v)q-C`Jpo4CnMe7`6mP`kugCeyKY;9ozxUEn7FVH%15*9J0&Z~ia3@rh;$3Kb21N`9&!si1(arD9&aFhG^wc{+R&+K;u<>=|S!q%bW)&<>X`VsEBnpF+P&GzR|}L47DWAn+S-nrzgY0w_dHa3O1FKO<^Z;fDDkNx=jHhtOvLp&Idf9%niF-F{-K2!Z3iksNFhPwXR1U9@a)LM`n1ls>QlX<CVc#qdhFRO3|Nn$%+ql~S*oh+QQbS#j6U$^Ipcs(g?HN{StnM$yCnT02eb>}kaH=MzEjGlyFRpFp%pu1U$9IPF21Ls)(Ty5}Ss5kQ$W0G;g23*76N>ZQjW1wC>iKPABV$pr(G4@|=FF+}atOE4Y;ckIHF|Dkv!dj2*<Wh3veyWkx?%ux4>B~KxzfP><50g{RsC`T`rQXSOL*`Qwe?3Yu{0xsCl8dcZpk>r{|=pjMgtldPd=?UAT8NHG_zY+tym$YNjdeGjh_C4&cHd=Z#@^U}EI(z1`WFIhT7&gF0ue?khfQz!eR47o_5^>vstjo(B4Zl5Hv)l0*1WlAPdht%b0GuLl&+FVIw7G?hMLsSEu6zHGdJxItE!eAW8()<SNcC`xOI|hSh}<)XO1$1y__QD5tCCq;pTU~dh&UXaC^p1WS3<9&&p{DzMF4^eWVl-o+NK7b@oat>z|9Ie?M3L8$EW78*JkT1i^z{6B0ps3%(ojuHMPR4yi>sVsKD$JVh$>6veV(5YwJ{-2@L{83W5~|8R^f+reskq_!$e9Bu&nh89PHP&GfX8U*eJtZ`la^XZ@L{KveH`t!E4AiErZ%9}WF!Ha*+q)T~%v*VC`@M1?M&2bYgoSKnK2zU!jtCL76@fYsOF@&WW4#MsmW;ud~0{}O|5hh<lVuuPO}!cE~sAz!(5t8m=+kQ|2Y`dhXS2o5D<&32ea?7GYH*c4GQmB*6Ab<a2@bPpL^vO6>8gNT7A%`du1z4$2a=-pS@@}5s)kl5|bMW^4Iz7`I8E^(;9w;*1lGIOd#6Lr1P%wfF20|G(aSQeFfyP>8=evNe_4t4!Jr7)+mi46>UL;WAT9r3YrG0?Q|-6aHxrZ*yhaAa6hkVc;X5|8HP+pL_XOX34MuZ^qcpQ+qb#IKi@I+f&S=X5+FtMyq!kj-ud8n|G8Vk0On0v7Vz_)+qf%a!4!oefcUhd2WB>|`|Y@mD=}TeEQ#gOc)Z?CnBIW`Pp=vy%}lnlonujj@0H4A7RWrN0Pck(%uHWN4aY{yJdJ0+}nvQ~z~FZ7z(NMKGmxukyHBzZ+X6c<B$f#-;nxdoK%}R5wf^Rk<wi!cf*Mny6{qS;+K-l_pL~q>~BPt>F(u-TnBj(h$33nhk#HA7CaAu=;CQ(ABFgrxzh^R}hQ*jNw>zDOHK2C;^Nd+PDNHy-&)d!&R>L2f=oUdM75VNKlMv<{`vqK*!K_m2C<olQand04%dUt#2VLd2-OJa_)FERu^327x75&e8+M2Nc0#j{v>m?GWMXM*T}N(Hv+sW)D2>4j=Tc#(PIqDk{LxrMIRZQf2<8e9NI2jMX|qJ9Md5{KFHdAN6XMhR^^-7?{sVUUqUK%vM!DLA8+YvO#VfCUqkdS%ACC=EUC|IML`V{IBI1BA$}#Gf+W@2o6At764VP_W_IbjfY*7?M=cR`T@9#WcQ_49io>Ll8-_5eb}=jhbQgJn<p}W8TBUv5<DI+!{`B9ipT;LWpLEp-$nw&-v1TitOUAtQt?HwqS0>^6iY<29L9DTL>#VjX8T&5cAtKc1GY|NsJ}nJg!#C!{8#1W42GozHGu|s#f5Sma%$E%3gXpf*HjA+n#FJ}<*8?w)7HB01n_DryOg7r?Q!hqpC+Vfzizcg8n^P~1gAVGkdGg7o33e=kOOOkd#`b0Rr>CZuavwC3B0adP1%Z71KUBkHpX7vdwoj-%iM;|*2NBS4bEX8Ts)yKMUfQzDN3~51WI380Jw5G+_L=6$e>*PG;`Dp5eUipgh;5ueC}lw>E$IGS5x35W&rj2)ol3s^h|gybZN1gUE|<P0%kvP`i)F_E)q*dT8I)}6V7&#G6?2x2m{hcq)8yp#j%YaFkeHKZ0G$lIIC>g0DI_X<(Dr%XgrjwUg@586SlcS}DX~Jc_K0QyG0GaYx7ic}&Yq~Zks*)Y7Q-SF)7H!JRDg!4FvnvHtUqykqZ*dp2YwsbG^ahrV!)^ew#&-s4&o1ntwlgEF{@!I5Q7hHXxNGT**vv3CGJ%R$U1vaW@S{ve?-ZQ)?Fs9w%f80NZEbq6u98}9VKqlK;_2QDJ~*+mPqB4Iq(Sy`uI9m11zr!e}<*>o6rG1RIg$ox<ZOnv*{r2B13;@NI$6qOnp_B>7?d+FCM9sOghn1&)pf)3JF)f^@&DD&xMa!^_!F`O{ub>ZOk`V+;C6UJD+lI8M80_s>!b~@{i!^nZ42AKZ8c{V_dIvGH2%B=X@a!je;L+t;P>YB2(Ub28}+_2eK~fuB0@=2kqmOktzCwSlUP$x4U#X-v_?9G0yX;P`Ho@@w3$^-sLRXr;^FxI@`ng^Gy8g1mX4|GtkR>TdkXGl<;XF#TOn+r>43_N0q;e*LfH{B}JE?Z<bJ_<fmi4o#^-EwMy-I{=N6;P1YvG8KN=BdZvj6y^HW@=kgu$sUI}+R{oUReANgRuj>1qA(K2~KxU2jz7`frCRkIibS-x@8Vi7TIN6U17^#+CXU=9wi&Y}Hqlg~yoKehPdl`#|;LFoS$RyZ_eAI+Z32-~X2l}X?eBL8aH_K$`pRKcpfdA66P4`(Vuj@gM?1|1|%9beBY&*-$Dp^x_pq!MvrDI^Y_xgi$rz@YIjhfS|x_Gq31vHGQg~d~5a)AY1F^In#oVXN^)Zx9{+K4Iio2D@A%2~wEh|e%Bdf9d-1`&LVA_rop5t+hrgnR2AVx2a6Lh5!`M1|G0o{4U7=`@+&r?w@c3$k@IWhbJ0^JGAs{8Wn-S1}$<^T_x#wsdG>+u4R0Id_|bd;djF)BJ~j>&sCHOl)QYLKHs3HzUs&lii}EPkQ0q32EiP=f^tJl!;Dt2t$I-Vm(2z1cmn$0vk!^bGh?!AGEP`{s)aCl2!Ht3jVb~qF?&CKflGe37a0}k^WVW+WM3=*+ZQdz3}2&jO6_7NA38Tvh}S=7(@hZjUwUyOqk+Jjx-rJP~7>HtWs8pk_$B%?o)R8ARDaW1zQ(DB!*`0vgj|L&%Ks^SJj>@&N}s!E9yJBsc%Ct%7%#zeAz-p8E~YP{PdoEK=YvtVA8wraE@bHjJ|?&#6Zwg{yj^Jcogp+)F+k0flys91zu5kdv-;~(i^Kj-Ord4MdY4OW4vmb^kAqRGbW_)z8_A+RTbthO6L#LDDqYG+BbFkR=>k)t1jt}|H&KA#VFp-KX<c&*NA=D25b@N9F*(kIFaf-nN}jSo(09)T_$67PbOUXfGG_yx{CMtff$kXQ<6c{VkNHMr8BrNK2ZOq=<DGO+eHmvl9t^*qaI8vp>9qUF$%x&0p5@O*X(@4vSpq!Xd-k<<SM3^!TP1=+B&@--n^FM@^t73>ZN+MfmoN!19QvG5lQlb`|v}64qS5{8l0l!T^T`3R2%UhM!O!1w;eW<n=0-y3%7$>lq17#(m=hK?mpaUS`GkZlc3qjj2f!q-JO+1yC583vv`d3!j7oC>5h9a<3ikiKbn4*;sFoFaD4Lqy2Z%pKx~c2EQk`<j>*PS#Bv16zYu$HzgY-F@wm1&eQ}!kFgOUn_A+h&&UM(BD}o9_EfcWfaXFaNUc^9fKmP|dp}_}hG|XNxM6j>)qoGWH<!7*#3Be}v{o?U+m3SL=L^sXB8;#baou}oLA~y^+@4GiOBf7DuB*r<(oASocWA9xKp$B9tvQ&fTG-9){zU;l((1QASQgKpF%l(+nH`k~#A@kh2H{7i3Or2GwkR!ZWRM!6az(2cbAf~t}o=PV@J*l?9PLeIP=?{x5DPIK4?3EMw$x6}&uKA)GjUNFVD8%<Icm}@3>k;#-t?;=R(>>WPq^KUP!1(gmUG7eY7>ZA)E<cV}@yV_24oFguWZeR?_Flca!4(7|TSG5AY)8m@Qet7JCEJS@Q(mWCzL3{?zLVFBm$Ot`gDbuEzDwy3OFr>j9J_(;;~@jGZnev;UYe-!!O(r#*3aj|@SN3-wM|J6K9#GULbBThnc2fGxg#$4sRU$^N4dPJy0fEA?N0Jnmt>wF7P2oDO5dBp5D<tn1x68Ud>%?m6Q2zEN3cz(z!IDv7-{>Mhsz9)qj3!7qlt}DEyd`yq1R2tcC=zj9=1`^yp4D;4alQj(^IRJk;fF(ft56kQ||Or1}hMQoC)>0sTzcxSpI!?GQ!lur*isaip%(SjiH!^fnH9nKAAHM4A)A1_-rKjh-+wXp+CU+4Z9Hoa+JSl_k-4G@U6OPz|#4sKSwrM8NE0*UF3u8sGgLV15O-uh_}so&|sdycmdH{-3_Id1Unmx&u)puO=&tBheE_J0zd>i#!Ti50#D#}*9|r&@fLz1E{2vDL3jbO)GQ17$R#qYA%o_EgLGeB4rQ)|N`BpwaZN?Uc1g79Ko)6R2=w|J#{7XV_6!TJa%P3ueb*8TprJ~uEF0<M7(=xqoW6+hTEMT|t#8s%%Q|>;4@6kXLLAm&hxx<AVI2h0Omj%vZSF+`P>J4;7eXu~LpBX@X>^%WbDmnvD#)Ap@G`dRu>bnRG6wHpBIx+EwxhIQ16og12sg5UXDtcSdT5G$@iJ^L>Pz(eeB+)y#ua_*otq!xkCI)?@^O$)CBxVhMaV74J$#~~fk-97NYCPpf`9;7&{x`oqv5S@xFB%nV-Hz`kZC~oQ-!m$x1N^qM#N>^Snyx*k<VUZLYfk8o#)rsfl;!~pFFzx@QOULnK`#iok_{d{bn`6^25dRpc(rJYq+&g?#SLuci_!lc$}gYfQ&K~a3T)tBj;-&*Keh8vJ%+nRaz!`c!Uv)$!p6t8d2spPyCxrA9#(%m7v>63^jAVkU5biA_&nMMkL3ejfp&z$wq^hZh9n9Ufgg6N{&_D6+Iddh4_^Invj$5`BW&yMY^QH*O^$za_ob=>M~ArlyckG_Psp8bYs0PsqS!%?4YWRtaxVylO3SpA-dS_vu6q^@RFtBq$qsP&bb<rT;2}18E)v)-wUdGiFbN_)g-9d-Z5kdDp3ZtpwLbl;)wN4R&Arf<$_8)epAZAI`xO|pFV9o0^}KqZB6uTL&Q!2*YzCXrBGH2u`pRkz7LuF1O^+jH5_g3*ylrBeu$iv29niS9V4Z(TO|Wg9;8L)TVgL#FH!NJjQK%CP>C2fMqHV?7yLm4;oWz%0AJ6+nm-7T>ix`x4^pCOrxP+0ao?=bAt*d}s~S`1OXY8JjE+Gb&IMIXa#uEJ-<)=OldV-otd;aNCQ1;9%W$H8<AXPQP^2)rhSfD^6|a&kfBFNFEN_@b73?UDU;O}-{uBne{@0D_>I3tX7%VgMB-&SrAAhiib;<t5y8P-dzkIN6R{y>0B4+va4{f7=$GZH94^Uom|J<<ciS>}VM+*#kBMSvg1h^csY#K9c8YQk(S`VpeFfqKvoXGHCwWc7@YXuZ|FSMKk6+O?z^zIGAMpQ|^Aq<;B#{Q`Z!{#jw;_u@>Y1q~eu(}$}-4euy87FGkh+>_4A*cC?h7C*u`Skq}4I77%LHoc+d4STJ8@X@d4{>uyRBVzMwh)Vt)Ykfz7`AGHCBEKMSy48ShDeLfDZAkF&;8`NZ~2qtJ%(mPZ!0t8wA<&BqeEO%AI~4%`<hUQGiA6eQAG#*0E@Epr5&yuH*AW|7eD`nI%Vt*qGl(;TmVkIoCbUst+K#s-x&Gj|9^jG5<v1ZQ`DINDRHR|u3}mJ0VOVBX8mvcZom371(vTM@_*7F%>TgzBq)m-()CwaD{%Zo9OVC<56n~2^gsMwK02(+oe(Qo1o<Q$(CZ4V)C!p*OT=S7{%~Lb_l(L#Z~{XAG~xKSe9+3`Vr(|z<;0zZq?IS_0%xAIQy%sFXSdBlD{Ehn{Ng3gBDt%%1}U5|@)E)g=h6lwxH&Na(<ShU8r%8!P65CfH}L```R#?dpf{fcC7y4I{(KLxSefTiapTiq-HKmmO+p%F@{I9Wc&U#>8m&VnoMhI9mv%KpF*8tHlhyjTgR)vI1>T<p1*b`~6O4j0PT>uxD}d!ske$OvVsVs+%j#G<#aTbqdn{^ZT3~Y1W?=`g^3RvonW0O_)Vb?CY#DqfTF)Bess$kQ#`D30pQf@kz}87ObF2_xuj>vTjv>BI;oY5LR44LC;6P94fXE|Lw8#hZw(KoiAv2u{7@NS}V-xFnNWyCI`W))~&iTaVSFXNQUHF(YvK{$uGq$@iBkNYe>Y}#kIz+y|Rg9gZPl9$+^`&4*OW(oHzdI`XPw~MO68|IaK>0i5u}!K>&gpi{9KQxr<;f+Dmx-tF!p+lHYK+!DGRq$Bn;B`q=VW{#bpsWXxrExN5j4N9c#EqC%@KPUBy4)xpCp<=+t4ET*Nm+b@r3OG;J+np5V>>czWxJ2gKx!CKlq}ogRQEqrmOb!os|9<zEV2)^QAr8Ejuqk4Dk0Z)0@!1Kf8sO$(D4<J1bFIhkCF^x<QwHNPkufD(^%{ju-ryvYKxXBgy`X&OZdALM#5W646{EiG~#xRmnFb$W-^ybV9bBU9+-IGIa#4dL8^{cRp}UhMco*3lju;YO^fFohBJSGjUHi@(7uz?o`3U@>RZP9x0!E(^#S=6$K!ShJuJjh~n!QfQAV^cv_I@!W=#ab;*VZ^f}#^(0t7S(&QEyK(xHlcY19ZKx(&A&X4p#<(Tu624N66)#}-2{-BeiclpRaa)ecyVG%oxD9XO0ZXmJjsC;;&4^kdRS+apPEr!^(J)J*jJMc~)?RE~)syW@O*@ld?nqS!sDCe0^kGcq5T6vi$Onjg{;t%Q$hyk$r1vG>(Ws-+pU~d~(a9GM3?ARm)wshqb7yJv>s`^hoJh?<n%$|!n%RtU}&_)Z2&}G1oXv(eUq01qL{BZ2R$!vo!72|QIVvN{$^}s`yE8>z&*D=mUx^s#mDkA&Kcen8Hta{mM(Yc4GIQ7gvcQM5qhr`DYgQDi%hepdEv4Vh-8Zknbv_M9LE{WBZ!={3+%0sQkLzfJV80pI4Ja8BrIhL8v!f7c`7Ly&-+!FzwCiZZ>?`PiTESu&o9fU6TvofPkDt8vLtNeSKB81Q-G28JKK`71+d2_VMK2E}Xe};!c)wj7e26N&1Rp`?9$vwQ<k8%up=}?`Sa}4it-IQY}+h2pGy24Yg)rUaHdA_ZB=OV`d^t42o>xq#H`HsCv<r?7+B;y}=MDfbw*=}=3GkbeKjT_dT?3DT5^q}-isj1dYB+$3HL)_=x#0KV(1|q@l-e@z?fW&S!2d}TJ*%g`hidlWloxTd4Tv4vCNY&Xt@F2QYb+e!b|65RhB&a+o`6EGX{S!e=@01O^uagR@rm3Hpi$g*6X4T3qgq~>ZWujUW10kryz^n2>2r3moE~qXb@2KUU6V#L>@*;Bi<L=YkgF~*kO?hW%IAp3|livG-TN8<EKHceb+cbW}0@ent_vBBf5w)qh$28)u=vdUvX~gA#!*P#ZA9_P`j|gG;g+Qp_A7q$75EM`Bxci=ODzzf~Ca0bZq-Rth2t-ed2la{0S@%)IQ=#YD$dpC|0+86u!`kV^n-rIR(;JboFcYa13KQ+asb=Ye$fgqc7KkCf`Wr@e!t_Sv+_7PPqrxa<ywPpuBbDNE7Ax~N0$uL$yO@Yur+&i(00O(^4@!B6c7(OM|EIP%3DooxtNg);pI`&ky18~Al|6WHeK8F>^(KoKf2}$ydY$MiS(L@NqTIc#tuO;;o||{sz0+|$B%-Y;L;Mz%gyY2fi$D#=YPvGY*=R7baE?72^%17}1ImqhPcqh!lzV)Fp)DD4J!7HCc!#}sc;U=HvP-+OCcK-sOhd<le+^X|ds9oYQ2#Xm@SRhPEdAIZrR_LFg3SE!>GHY|b$zOc8=zJ>8@wgR`j@zSi(N0KjB!hs)4nEf>se~xn6-VcmWODo4H%<J?{bztMM?(i`YI-BHZTkEJ)FsM|I9?(*RgZ`-uy1S@P}%GSZu1K-atNm;hQ7}-9J+G^FzD#rP}{5E;RZt^+;IKmRa{I=I{b<h==z<H<nklvDSF>@mKB@wr=9ZoL6obrmJ~{+_k&*H+;}$<zy8!5b2x5Ws8XP&CQX%Xro0VeV%%*+6u2D3d1hTfsJXN`qmwmx*ZEd`W6s{TM(@^QE8;FzIUB|I?|_9Qy(JI*Z#t}BH$v|7hEbe;Fs$w13v85qj1OQu`nRWJk3fjp+x9nc^z|IMQmJQW|PEhSh0tI`_l9J89ilrZv)h^;}v1VM<AHQ&1*Zebu2JPl)!tt&}L6r-q8h`Jz>Oc?Mt#wQ<LWz=gUMJkm^sOr%0Lm>7BP_E@EyJh$cG??|C&IL1>qjrNWEf<O3KrjS*zg5)f@^*a=Lf5%U&s3jKNntH@cmK<PS6Z~aEa&R~>%%9`qQ^2^Y@DDMeiQjPbmkg(?3T>V;!yNwnY6804^xKz{(iEbLKRG%w%?i8~?CoFvDyM+&GGtt^25NuTsRU;f8P6uvv!~AKDMhS`s-@~JZM|#z>YD4Px9PtBL{UZb#oI3ogjw#E8`kXkxzi70R{LEj0|JG=Q-z6ZGR&{SSl?gybbPm*)HRZ~IFj2x>trC1fS14gGY|;t!^|OJzGcp^|u(p-5K22+^v+mEfuS>*glhezoQZ$xdRXQ*w#8NHn2krTO*TXVQG6Lyd&syTIWCbgJ;8+gVy_#iC6sLa(R@3JR-{hYX&ewhbk@{lkJT!IB%6&_IYo89=jrrt!%uW1>r|{|pDlkKyf_ig+j%~yvYuaK``Xf9*5hvnYb?sI+{wYEVC<;srmC<guTlo(*sHbe|!HRNEehV%J^i(L1+g=_AoTjnn3bsX^YKzKd?Is!|lY|X&pv9&@gT!DU(QBn4;s9*2LgqBA(7geXLs<Ck7voD5)c%&YSS&0E=xUCc`g-;Bc&)t81vlXFZz53x-&3$l`+~3}Hu(w!yn)?vN7KMWtX{z7_tQp*#A}GKfEdBhgHy0u5lu%o;l^oVWgv;H`NU@3J{Wq)DCc3xX$H=KR{2^I{+EQgYF@O6z;2?LtJk(hl^dkxc}qGR5OiT28VwPEzOxi)(Zk;Zl*}xf;j#rfV%#pWhBQRPL4$lS|By&1Q4fn78nqpkvO!990(3_Pxw7FeK&72o#XU^yDRA&GEt+4s!i}tYV6GCm-{R%L?G&N@W)e#(9)v7=aY<nz=OO`6gz<|WrS2-!U_Ogx0XLu(9|R130cD!zb*NCTOOyc;VxeX?z_?WR-YGMOz^U{-1r(kbA<ImRQG)lSDf!8poO8T_jm&w@VXJX{3$^}Zn<Vfo+3I)87oqZ?j!N2a`vMSkWZf7&3qZx!jIs+@YyTBJd2_nPM6q9mNPqWBSmfT9M1eungngX7?y76LgqlXvC3exmlm*#=c2Pl-iLi_!?yP*WDGF`DPxog`<PKg|C_(SivoK$f8tlH9TqJ`ONwZLFp*%c`$66<uYE5bPAVXTYy`pUy4JW9aJGG5w66R72D9zjVa_m#G(a)x`TAtaXtQ1xe&B!|o@x7+GJqXeLnw))E(HxK6lF0vlH-#n&{x@yUCqvDXCuAyn(tonp>1&A1fc0h;Geuhlju#MKpmzhf|L49H#7NNj`-%BWsMxUk|9oj=)(XESI)d6R8+%u%AfM4`3}8aXKtw_h4Mc&1xrZ6i)xz+kJfh(l(P6FGinD(+E2Gj#@V8PtXM~1lFA8o7G8Z8N9BEw>D!~Kqu}18H2%?QtQMu$ZHFF`az-!cqL&9Hyz-Z$YoOV?aPLFtntk)>Aa9^5yBFHOrj7B=*6-?dC2pX`OUcuBKMTql6we!39l3nvFVCP3_2!gPH{}=n-feiUkh74WCJ1wb$-~QKE-}S%$_1(X4PN#0)^k?T3R;Dj{V+OIPlhvd!#|er~dp2&Cw>}DIOtm^>^ThJ+m^C4Ock-b<=l%NT8{F#zsjP^vc37`ypJUqV5BJ<-&`Oj^&jFxffsdqZ{>r(-3V(*+?tFf)R2g@_GFjtR^%SyB82kWZ7ha@BTo<JNQQp&#+%bs90!Z+`Z;+G9VcMQJqVYa+i{>>u0{3L~&f5nw_=u*AcnG~H#t{Ky%WUtDXzxuKdvE$!pWMc+=Z2eR_vj>QMm?;D9I8#_*4$AX5~VjuZ%hUU%}0A3D>v?%J={E9C>$q{I)n{dc>FeLSmn0Sagg>BU}2De@7zh0a4g=j%Pp5#SOrJLDC-&k$C1rC`GCfU@qnJStxt5*2@Fc$M5+ee_>L?U7Ta4Hk^okWGL2ht_rN|vAkgCV$euQA$<nK>?tu!25O0b08hazFqHbBg|H)08IE(cY)aVm@=yE}gMbg)KPPjW9YCW2Bg~~No<}XfoQQ?#0axr#}-N1uvuy$=<DpYO{J<lO%D(JVugE;m2soaNct{?Zyet}l+l;edYgt#4GA_4+EZMo_vXpE@a0ZolUeJLR8tw_oGc#o2C3M`dZgfpTdq5$+;--Y!}AS*$4FDuEZCk4QF0z52TJ&1ODOJY3|+dag=16aR>tV536DxLW9Mz7OQ!+~!OQ+G#k)X6omlBpYa$xZKhxLqD7ICZdYPqZdm#{V%Hk@C|pH#@Yhx;>qm+RNN|gEOPeTHl(ytT?N97{uOBYb$Djb+pToA(>9k_{L7v7=-MM=6P#>#BMV8q8T->8!`ek#L+i7s%BO;dP(o!mkg<schiGL(nE`V58TeS)bgW2hs<S^EWnrut^6{D7DYCEBO;*1IPc=d+NMa^a%c})oK_m8pAU_i_O!9q*wkqOnG41E-^}F<yr_0gvFwxIz8~iJAeQ_Iol2V4EYkwDVa(-qQ|2Qy6Cw}l2C<(M(vuR8soo1u1}Bqz5s2$S<h4&5yFm#sbcBg<d)2<>TnO^LQvY%k;fA7FC`=Jv;wo$|)&Uoac9%!zd@g(t^{C)M#Ix3YtWI;Y-ZH>Pyn9Wr?1Pbhvr8){uHMMc^IX-Sl2BJgD`vdN3!ZC4fmcF$QSZKqsndnu_$-7%F$;xT=ZWdcO$=w(+=}phF)??-gGOCosbUW)KlWicvO@dnurl0xJpt-;0lUArnP>Cd{qmhAs^d{*Y3tC!#>wWJs$OoUO$V_IJeHy8oT<jIy3>cxX4c%z<J^!NP*SS7Sl(f}T=F!%BA;rfRe^bi;Z<OgDux$io;zovqjM1qHO9_QD<>`m2G@9IJKDe&2)r{2>x9AkFMN@a$(IZ?73WNL7Gk6qB}d-{(K)vM;{>m2fU^Rp3D{-%?9G#uWvnORgIsG3vxoF6-aiBdT|bNxlm_p2#G{Q<{^FmrU;hSX$Y1&(SgWZ3RE9qDbnhPe9ius^HtOpIqR%q)XoU49Sb2r&`7o>+u}|~h1_(;sg!-^AChGCclqlZm2&Ov2a;ct&By7VNb+*9Jko6m%Y0R;*RdnuHP1B%eV*gal6n%!8flhQCu4ahsy;d_=9V^rf%hiL7YFfDK9o`(6nqfV*w%|(7{ft#m-Ue@o6rQmk)RAfEjPF^SmNPc~$W;!)^2xx$KTvo%(RRkH62>wI5ow>dMMGrt@giu&{%f}w+X5N$&O~1j87qeMFk`i8^Hw=ozYEngtlP}ghW`tZ*}O;0o5#GX%-hYpJ<R(CH`Ige@zWaD;P!S<NB4O9;H9rOC`ls~zF>`4oZNns*0MK=JgCMGJulm;t$EFR$0AeS`4nu4gGZ08CA#Ji*alX)pSMh<)niwANOOYHoVhe-8qFz4Q*P3nv@~Zk|K#nvum~?dQgnYvcs&I?=j&&im%#82e8{{{7(R&g38OC=ydqCSi)LU6{9V=2uRKV0I@aKc&wfXk@anG;`sQ;XFn$x8?q_2HQfS}%?IpoHCC>bB|I3Ih{O663czWfUh-nw_jq;x<$GwP#Jn?^phU{MiH{ieG51}oFAs52CRKBak_&0VtC&+m<Q`ygYr|_T?EhX@0*cz7q%(ul&OMeC-8}gOf5r0PfpHz-N?ZZhsm*CHc`f!V<+3|QdHb_fOG8zJ}a>*M;jA}H3BjZRm+`hyQp09XqyQjiBnn96x;oJ{WS_JvoXR>;?384pzCmA7-CNsXC(RVB7PIY5Svcb>jNlb|!)vsu7?<44Io-q0*Ysb6plFj72<+X=l`IcYuFtEWFwq4;kpqP^pa3OvyAD0G<gy1F$0?TQTy%QmJ#VgiEPMTvYvfBRF9!v6{>t}05^g2X(OE4I@AC}Y*U*XqEZvb<{@~s5y^NRL;o{n?qe@(U4QCY7n+js&Z0nM8d0YA$#v5<?~N6g0~gPZ)7!1CxPz-0vTyjYfRW8e0OW(h(cU2sb@Ow>cu#VU)05HJAT;u&fY%tnE)o;0c~D9ZY;c?om>ikc7R-rPFTstrddptZAlL;FJk@rf?l?bLt&+$_l-K0FZvD??o6^lKg&v>3e!?$_ZVKbB3|fD0F;=dpl}7Ll$cqGKAtV&mh5enuI|Rq65H>I0a+w;#lSrSf)o;z^xu4@g93%N10@v+cyG0>ICt?(R4%LktK`6^MkeQIA$XRFgCx3v8R#;PL3<or|-eQ`wOqWD>JF_W?j{Eo(DIQGlL#hfZp3h_=C(BBK3l@Yu-<e!ebEKU*(0Yomtb>S>t|&iDwr^_<iHz|K#DK}J&Z?BIMmQpv4Kch~QBfTLAZ>{5dqhN~%IuDtW{O|e|hB+T{N6iXBcR}Nh8v@g(KPc^c)Ch8H52|X$T$>e3N?l8#Y#E2<*a39JLn#~YP5PPT8YiiC|<!74iOQJT2X4#ygjBZA>4UZ+xGhpHhA_49b92gp!HQYn;v^yK;8LA-@&ycLxyGVC}SGkWE4>F?cAUshF;gU)71F<(yr)MA1PAr?=D}SR|o1adR-0Ny|m!c<<(3t+>bD}w)v-Fq(^VI#-^&;<PSDqhv+`XG!SX1qnYBQ?cX!#zv@?jjY<?j7P=dQe(W3K$BgKy?c)N<20dHEc2gwl-c1IImra-mZV#3NveFW3}rE}F4cWU3=aqd%~4<<+mQyjFJ_uDp$RUk8>~UXYR2zRcBwtWjgFG~KDB`C4TFbI#r&5k2|(MyduuEb`{Ajyt<zZ~i`SLd4L$4j#kd$#cH5F{bWc5Y>gX+E5!nmy5Rx*6OF{F+UVXeL^t>3`MMW>po~4p5s=YM{j!h5UL{=BU+az$0y6XS+T8SbVesz=Phm8I^s|-*rUmRbL0vfI$km?y_)F>+nEuhlT6H>(!gVCti!hZR;VUPm;rC&)?=YBS{R0sQ_cBWI<XJ{)qZ(_k?e7x$$5?+)|5*-CQo}kJ?+IaDdpppz?F_lDF)@#L8etkaDpR0>{3#adb^P@2ncX1xjij))4UI%db3Ov`a@BcrPKERu5uz|93PWk=&omjaujIxGq?Fk>Rx9}zDlkNwc(Ke$c}2CXBNmBjgolc1^D}0+{QN{m(&9mo;b)mNo3=tuxA-RC?lP#uP1^m&MHfrdLKG$GCwGs_v4lfF+Km6x@6w@^ydyIbU$2GhcA+te})4c50v`xH$5dQICUDwA^^qEXgdt#vBHIH_thKa`x!BAN^Rw_a7n7o#=J}q{+!?(><#AUcU)z_!JA&gVKz5EG<S*N#m!$~l&DhvQhsTa8(%@NKYx2CFZ(=3Xoi(Y(w?7o)Cyq)5riW{lxCrbX%=iGwTOqCFSc84qR<AKY?d-_G&51YO+f;EPc*~(`-~13vt?XC?8P~q9@Mc$0WJ{ktwzgIpyQ9s6#e}?&2b%3`4`KK^K|ggTQygt8iBS11ztFiGd+duC5Rp}N;(C6^5ha?=n%L-L|X4DbsR&VnpR6Ay%oda^aS5z(XMl1XD1B>b3qm{eQu`M39X2B^3e*<H^c2sEn1<lu2!4#5@7NQ&-c-g!B!yV*4{VQX&I+kgjWHB1tt09#=_M58EicxI>P)O$oyg(dWE*UM@qY?Y4k(cbPoG~Ou+tPoB~4Lu6c(%6~*z|>|lpjqC}@7F!Ww_$jH4TP+W~BaFBRop@%++>lrNTkAV4fL?cKZhvd~>u2#A|U}D*@!9#X51Oz~ErTa23J?j2d>TbCAkbP426o3=&USgO5h+aV;!FRn`^`ZclRy+lDvkl9N;{$`MgY#=yP9!U}B2W?tjFZCk<jY|<rdCwb3InZfY4z~fcTfY4MWqs6YBO8tmfDbFVL4A$bEOMT9*D^jSuhkRL5>3XJN#_p;}XE?y@*I>C~~Y;dIBSr%BXLkt1Ya=@ykxn20z_1-cGgJBXj+B$AVqt5xZ4rXQecUeJ|G`yFU<M=QE-ZPM&APqEsxr_$EFilGBOv%Ffq_;I$D8rM^ZvO;AP%u9>io>5y;)b4D|Mkb8cfhlE07!X)nlzsummo==6<g*OI=lDx4?Vc8<(&N5U+zGten;IIc@Dt&iAlZgZX+(&S3n}v}U>RUHa(zXP12dq<n@8T%h*y+!ea5B5zSJHw>cu%{=oJ{izCoVuY+$?Xz{Lp6gHne8)=0gy^h+@x2;+)8c=U|69xb+1O;kqqjrL1qNCU~cHkb{eH&^J2+l(t3=u(m@)N&>XK4%WiZ2Fv_-G7yGa{uNBaX9953cb*=8POW>FqskP^*d7vH^~f5ABpI4@cbM1~Itgyql#Q;wrdEQO9VD7W&ln<a<`$FD8x&5X6oXyPJ|-p`dv!by@I9?Q5q95Uk&Mx9ooKpL*yvj%D!?UC37exPsdOj~Oy1F%!bJt)qUVn^0_BXj*uhYdWGCEk#JveeZ!;fhfO2q*V`G{T-F|r|cIZsY3D@3)I<qr<863UF`Owv{0SJqwz>1%s(L06t?cr1|etW6E@N(TQZ{`M{o5*##{^tmM8jaD*$Q0(NP<o!9{M0Hye+ss9$nN9^OCz8`1OrH?^>B}GM)uI%Kwu;P_n^s)rc5x)guhI{?E1@ssZI?lFFWI;{BeqrSc-uvoFKVpXq28wKvYWJ5vX&~sIWW_oTvb&$RXS>5+$Uo-}jZ|;zt1vZRqinWB$<#nrIDX_7iz{JS0Z-TyN{+7Sf#rQuLc3Bm^9|I0yFbeW(FTsY7v$46JV-roSlKBk0V5*o{2a>frrn{&gRmU?`u0zZ}3_1wA<|hD6h9O<Ktho1E7EQ(L%xC^WL3x>1hGFpfCno=k;o?vlve)T>5{PhUCq*jkPQqQQo*!ARxgC$dL)jiF-bBPi8VlIxdg7o;uDd*XRZc$xuxBVwORof2<19b)y4rC_$slq+kX5i&@^_HeB*`^tthjntHqG`5!Es+%_1QY2D>)bz?ur!S$tbe{Q~_J_RPFxqKs4&hnQyOj2Ot5BX7syuz5Jb}r3o%;0K!(InjLBE&Q{-RDMNTI}fQAv&bC8WiwE!dV9y*%)GZ(T~QJ+j#MsolzZ$<gB^3+qsf$n5DE6NhvX;eLZtiUuis=hjgni0AY3mv6+hefx*@ZM1#*_75*{|3_nj_Z9ztcqKnX1E$N<dbWjc{11ew^#8uW%UJ07NwW8s0I$0TO3-HQqO2j%`dBW6tRdKw(yxEzG1c3Ug?e?^!;J({%j?FFdMm-&ZOI70d`D0E)#{9Iv_i%U1acxEI6COQVz)xjEFw;KvhvVKD#Ge(nl&rNKohEVj%bPa%{vk|Z&uz-0nj7xRyRI!tD8By)h60ww|Xsg=&j1roRi)PxSe<_C;%<st$dHCoeOTY_fE%8X>zOm83t|rQhCQ{JwzXp<t#LKi<tOOH1P@Ik)EO}gNpl~$lct^5HG>0MD4i(jBR~64aE_S*cqtLDI-`t*BVeGz*_cFgZ&AakGiSpx^adYCgPFZVf4kp5=wp<lYC=KO;0IhqSx>CDeegZAB4&*l7xp5e#{02rmYW52M{a-tqW}oC}5HJO?7|)OE}6yoHP(xT^+j=%CVK^=cgLytRjW@Dp1lNs*R>Iuzy=EW$iewXIZJ`BIcvY5J*nRYN^liKm=r_XlNYEz=;k>qyI+>R^Sv&qtqOx?hZ@CQ5nJ_+h~Xgb5;fzXf&?Q8T%cV<&SmdKFbdj*63RfEg9)Wl3wg=qvL6){_~TCy)>vX^MRlK9hOo=W3}S~rvzdHLEpFsdz?%sltX&qxn9&MF!u@$1Da{6aOuHI@|MFDd^w1hK3C@@j|`!A-%gDiMYRO*GCj@N(#fW%&!y*Eu+ztoQ^Y&gNbHO%Q)5k;rSnh;3vg@H;*w#+QGMQrCJ_xsMOLPXCj&L`61K`KB-OKY%tTQs@ZS!23Hz!5Z<H>^&S4w*UStS$(1B=i_jH?3=c5>{rN<7}FgbW6GoM&Z!>%g)C=XyRC^nWx2A(|vA$mZ@a1^8#*>64O^S^&Hz~;IU8pO|Nh||aD`>EC$fO9A_zBZk@ajGAjran1Sj3@y0aQCPeKkgS$0{xm$8<ESpr$utaC12+}g{)O3n`ZBne94ZJ?54*HZgjMG?#pZuBeUjQL1;g#7w-Z`v|ng`e5t@vryL7$gGD7`$>I9;E;kR(<z0rJWoM-$P~P(^o^}HMtg?t2^#bG-9QWdoEAL1ACE>oJ1VH(DG-sZsyuT(@eVvL!xB*VQGk1JOYX3c!wF-(`QcpWKiQ>-PeqnAv(H9{4U`FW}N-VNZgVKuAaDz{-U%b<&#HX~~1}`|snk6)cqD0>X5$<sBO(n^Gd3Hfve+mG!3k+Zw3AuEN=Tke>G>yP_m(kl(Kp;GT(Kwgi(_7oatws*@3!K1YArsNOFaQk)q+mc>1XsIvwQw8uhMn#W#2+3HRXp-|a`fdzle-XQN*9I-va0UQhZfW0#Hm{UV96tHbCHq)8qU$kdgUF4r$A-`w6P*$zS>%Mk`2<or5FwJP{giB9nh!Zi3ZR@pMkBJjW=3VL}yD-OM@~C$FqF&o_7eNi7{+P8es2T-@47moztT+J^akIy8pvmuTOkJv~)!F$z+T3nF(y&>soYGpXw#KsXzz6onC3?&ct%Q*kN97h)i$r&<-d^@+62loP5#*-?}i|LZ#ZAWk#tkR-fR%tt56FyBep;lFcr$wO~G>kR^*nSH;(Ilf1{weqjd_1$?pz@8lettD^=9QfSR<e$3KX$b&jrb};1DJA+s-g6YTZ-A6lPa_Rr40CEB<{qEjL^ccfi3c8Tc#L0n>LCz64;%U>K#gJujveIZISb;o40thUS!h7|@j6sGJqdcHrK_feOKh$oLdS<wZ;5bwGw8K1Q#4}(vurC12C+j$HuXI?a28>ukZwzep06P=yCz<kdhsD@1M+?Ch%uNBt!Qe9J{|;4Cj0!T(Q0xLIfrp*uGH)?(z8V$y^c3h2x0(iV!TjO)fWI&C^B!tCi+)g5orhEaOt3>tFm*r4aKcV55A;w_U^uWYF68-#thl9}w-E~WS<n%uAJc49>A|5%wDAI;VA1OXr;CQOfG0tVX#ohL>jaHeJ-ojmE(ElMV~78>k-EgFck}>y;vv!SQz0eOQ<8zshRI$yl1<?UIM7PoAlC`t{n6MbOgi3R-eR@HFpsE)z(bO*eg?1gsJ2a;0+0~uPa=KKF3yU_KHhM45Wcx}>SqyIn0Tj&C$3P>E$icdNhk17`kHqVnz!bahZPb2*a~&fdKAnJA#w`jufC6U81kKhM00mPSQb)5dm&MPbtS(y%H&5<jT;`cLtV-njL1>F;B*CXm0IETt&i?(@}OrN27x#05(K+udeL@wl;XBzK?=^sNDZ;^zhDMjB6y4c<EhQf%4N#q8SU)BAvUu2K&^C{J-FZdv!ABr(LDbT*?g{9?&%zM=;eyXmwTEJy!RIm^82634^N%={LH5C7piE9;09nT{S!rN58Lh^h~}x5yiTjFMz&5@)wc3x0cS{l&^x*@2Bd@_<?R3E8+kw11OD~<bvWGaKTHGsr-pz!+W(7k_c0!9>aGfJ-Yr-~nf9h{Zg<GTzT%{7+B3)KyaS2eg3&2VB+m%=-)zH%ryw%LOH)>asHMH=Zm==B`+&#YH-hd)yDQKF9#i8h(M*6qnpngLDheKlPtdC9AvB`RR?8Gb1+SUAWuUo4+12~NZ!vX15rKFpXn8PY0YvJCSf1(Lh^vXV${wU&7!ABcbDOj&g8;rf2Y8T6;sG)+d;F+hIPF_BS%5?GRz{aGBiIVdEs2A6Jpx3+LAxOlnn&+OWzBLhvMp*wxED^F=`KuB0!k@-i(zd{8GEk5>$hp&DzLt=(i?Q%skccF@!4!+v}G0kqOzJi(l<w^vK%Kf1hKo~sy%e*xma%o*1W9e@8UJ>W71FcdrnWkKfY6o3ETMPBRlFo>F7XagP)%dQnF}^qB{tft%C=}f>i@3y6+Q1eg_M%e+HIshxidIjo7!~y<VQ(=dz>5EwQ0eF{X!XgBCSZjqTV^tuE}1-J$)IL$3uqWQ8~m1sRn;!UnP#I>3&vI1y-oY0HQ*(;-Y#5KpQHnfbt+4V26mLD3tzmNCOwRR4u=53wW9c*{{g?A;zaK?KZ^>`HCKa?4-n=|YZ7=aCEMAK%a7z*LY><Ft9ePuNRX$vuS=&-`cn{AB^6#6hDGUOK5p%<jhze#S$(S>tK2ZXOfU$~;JbAAhf(twCwSzPg>}o}7XFAMRm#-6lveODnV4<+t8^_rMerp79L?#(j2QgA~{YUP3Xeg>`+vI(Ahuos<`@-#Vd^t#8F*){&f#JZqNu>i{5Z9naK7tPB7SSOw*Kme|>brYs~v=jbESNjzev$uC1dIA<~iMlV9>A7v08GWK0`&bKR;-SZL%$`IoUF_ThuGoHU;<@wR#ZbEEvHVS^EIuUt4^3u<9^mr9~>EY=qde57>sWXF)NM8DeA9n6~v1&KNaNP(}h?9P02n)?joDI6JXq!*>H8Xg*SIj4EDX!+pbl7gEyEYXyqpvSSI|A$L`GGbL+q02o^SYP$CmI0W%RGg3eV@ji$r?Q@jLYn(6C+xu^zaF@u|jN)VG>Xke!%)Z?*E564^_El;|sbCoA8opL6x%Aw4fm5!j#I;TRAEYeGajnqoV(5Dd#s88fv5dd&nqF6rqj~Ck_Wt$Mtd%XVqt7;9v~SXblF&(%4ee`G9_hMg%c^TEB=MBHaS0WSe;D2KPh3tiL}&xqw9W)q`9m=4Okf^!BswEp<oK`D|<slbp+sf>t;))f`ryT=14jdcu<RGjlg*+`^3CU}AZHkRM>}%uL*)A5f8uOYksEmo!+<FY$Z~;}VRZ>C50S8DI9(Q!)5u3%avE@k^MOCrG2vOF$P;<4P|9Q{)^UWp)X)<72Y5WS7J-CTOpapqC)~<hfn;Wn$L7WIaY5yaZUOali6rMYK<*XIw&!u$uz@%IfvzPixdG;;h)?#ytNOm$1k_b4N|k*^oi!@#AQjmshi6cxb5r3kJQLU_Yc$-i%8!iTy`C`#7tk9-^q)=mrbg%s8(dCe{>6g%ht1<_>wA_t3eeAyfxMIUZDj)qgY>hHTYmwi5*ufnbfP%QwOuXJ5ylc?av>$X}rn_;;GSo{C%9Ml$;G!A3IhD-^XE;2E7V!MCA?HW8b7_7wYST0?=U3vwv3#Dm!t9*7F}0a6j6Q_?4hQs6Pumz$SuTh`OvmSW5#kVh`&w<LZ(U!D%$-iwtWvCZ@9#Opk6AA}J5f1tCa%DHv38#R<qFgy7JKQa5w!gV6C=&~=IHkwHQ3(sRNN4u#)NNSj@1Q+dbxbA#;p*>k34%td<rhCky%8{qS9qZ%D|3G9+GWBG_fNbXmL**d4F{i@H=Yj5_mIhlIXca@F6Jg3Hk>$peiLu;hR~^osAEwUV<h@fN_Ox-H_|Xm!cw1MzJmC&qEFL0j7TU(n`0HCcgHHtTYhioGODjIX%W(#mw<Dp*Jn(^_4c`wjQ^n|Yn-l2lBw3y`<N@mgtm?TvotFs(I$4<xaUg2sGiRoP!?6mi_(@0OU%_{a_D_0}BWTld2fja%>rbno(3*h>i_=`?3HDO3!TbVgNl5TBHRP<s-S6BnMR9f}OqRsp4?^1r(U8+;{vO0J4dV*VjNw4o!;R08iP&R|5A42yeTna1c{f$7n)_rHeWupb#7}hyKAIw0KykO#=z&Cxx}nlQQjD{9Q^qlUEDFoLT_c9f$s%uxDK;MbfwX#Fv`{3+W`?(#c=zox3GVL_1YJ304m=hQ)mvSE!5rGTe;@|${n$hV-3p&Vl+XwWx(XGYZ5$Frn{BAOc!v+)1y+tnpoyTOYszFL2;n_kb;xfJR~NLHw|W1%uZ6)-h~t)3<jd7rUmS{k<(lchbp{-P7~y}k7{C#p0mDcRe3^Q4!r%@Pwm>%&C(AV3KoB}t+tLTknS)u^s`|lB_Z^s<xU+D-<No9bT<no5{6tLFWVmwvghMYpWL-T_zVjNwx-dJH*5du0<w^}M<f|s9MV@=59e2FXRGF&1Q;i-a(Xhr^V!1;<Snl%2Yx9X8f|EI7?~4oWcexlz(_SvS*yByoXfs3<PA_i8*PnwGndfsGN~0p#@q49@>KvSzX9U!^!2#j7A$)HWf&8@CxUjS_i$D!z+Sl$P_bgLnQR*!_i(EmM7|@hd8n8!;+h2@ecnFJJz`r}<m_c{Fqpo&l!>&ALsNmh|23f)cF(9_WU?2;<_Gyc!lJZQeC<E13W#7()d}TwXK!QzY>=3(~cB=JF(!rBG&{Lg;>Y+ObaD7qN_#cW#X!zWL)95>>Wy!;*hRxaWG@23K;L8nNQ((EHM$Hh4(0!;C&5Gsz2aR_U)g1UrX8mEnQ-pkf^Uu$OO~a-q0~Pw;@#J3#C@alH^~SZOGZLW;HOX8J#*N6+MwBH?j0AH`l<djR(`<{ec-`wK{=qDOAwWQFMcR~03$14>DlMgYwNVY^od;HFOlfp#Lr{?~@14&IJ&08!_O8xj?5>~z`-}r~C^WixEyt+_0^gUyDmtKT;B1VPJkpC%1h$3l%Eh^Hhz@({#WHTxB+8N7;?%(ZyW(-;6>+f1)l$G@M(Jc?D^U3=JpZSIJiq_XU-)o%x0rdOcz^lE!7DC_d@}Dz)<%@A)m_<fHr9&4CdkDCw+z9Yk_$EAd?w1rrghasd#-_q;iYwWntS>J_MjFp&4#}U6`y>q0{db`L@B*9@qq_*FkQ}YAXKLx&~*lOo7ezkXrFn$GaP5OW!4jw@6v#H55CE8mj>c(ij#12bEo|Me7!f~KM2iv-yVy%Zw#7w;#GY3e(wJa89gOIb)O6!3@s*Y=Fpry+0`qP>H>#5NnM&7<jFudIf<EW)P>*_-N0Wf5t@67-*)MtjMtGIFfB$+E<iJ*og}hKd0%A@gok+kf`CkjilmLQ1rt((!j#BbsT{d`8R?o27C}CUsCF?GKS=Y8$-{$9V^)k!rTCMgkQKRU?t7b3cEH{>-WRotaYi?BDov%!5GXQ6fUIk=z6tY*D1NR;Z>^Td=AgOhyaYeumZb0_BthK>@Ojx6B(KstV3w;Dev^9?r$Hbq8`M(o?0d7w-V=66T~4S=f6D9EF_*znWlwywQOjtOU;HQ*_mX#fn;+lgdhtQ`>^Nd%C_af<j(U1hZF3%8NXqu&GarPJy#DhgaFDi}>S;X+#i#5bm6Ja_=s0BeZk5?|cB{Ly3lCBu+oGxsn-+h_?s5m_y8QTffYP&>yLnUwKzvHTIe-;{3X^O1rLo^ED&aS`o;%Kp1cb{MBtzAXk;#;7+kum8C}&40W!7yVU}DT}L|#>1B%TJXK<)gT^wcb&$2&YWNR!{T^6=;!+0KXI41M_mdZnI1vRi}=cLP`pGCZ$7DU|4UrC{*f1%~zRYNw1-MpOie97f}EYUVx<rRCKz5gm+9DAX$@9&%u$?PCfLHu4^rJZ#}(LH1&jsfR#x8o2R9n{&2}lE}Jdggzef!#)(0eJWfS!GUKvOoI@~3#l)rVdGN`7YjTLvjYa=YEY|avIQ8?JVu%!w{KVs(F8K|-Z=USLssqdU8-+7_~7CUZn*RUBcnci7Ns7DZ3l1{Cy(`dDMgHuYH6?QtpAhwZIB%${^y*NS%6?eYx_o592nrNAiV?>AJdXZ?14f#vrpeJoy-c4w3}n}1Y(=n#Q;sA*s!10vb%!jENxB95}^8On~V0&%VH_r$j-8qG;lp!K?KGl+LI*hk#+o)CAn!->mZAy5g=qc>;+Y{$y3ZHQnm|6-q#9;3}%xWD9%7NALnR^nP08dh+=dUgGR%qYc<3ie5g_KH)tZ17^8Qj0COfDhAN94=7@m7`&5fL{24Hx6!9~P;$em}x#vL}!twSe<8;MjwLb2!%ThUL3^FbktEOy|o~`dptE25-%58jF%IytRAR70C789b?BS9AgqJTE!-V)fb-sO|=3m|etHavRLxDr0`GYfX!z$wYOFSGp@b_wunKE%dRO@k~(?oS3qK0E5A@%Yk<E1sDys3@ld|I#abOJ(eolXlVY!hdy|BX?{?Q#DiLbqI_bq(3yo+G96apvRnmfh8iaU!h!q`yK%6RL5Ni-ky)g6GBi+VDIucpa)KPjI0Es4367o$1@Z%qi!1_X`L%QayDJ^Si~Q>{BkSK){_i*rkANh*8U1ZTM6)h%}Q26xQ4(0yW=;tsGu!*7jv@ANOULAXHuo1Bp??OQ1z0fo;H>~lqO1^2A)kZPNa}s_q&D|3f+}$M*%yk8~_j88qqL0aLGCaC`kWEg5x8fy=Io+H+SDG!4RG?og#fX4Ndzl-R;C+yMDgeJ62+Jm#H}Ja-_#%Ycts8AJ`X|?{dsqiDV7r=7?5}P~iYgiySHx4v3h0g>d+>!z`DntoK)C3IjUgXRytJmmmKO%2|m;)qn7`G$VTbV33ft5`usAZooFKH0GJFQ(~kYems-vh4%RSx&WJLx}6zRQ*`+<qSvDIHI{4E6Kdk8Kk&!HZScuD;<Xv(6ilc;^a0Vh)X|$nGe1$0`&%FUg`>LqfWP^}pNoZKeQoyF*X0lXWggwXY6kw?x?C;sUpT72=mV6OoUnMFD~p#F@qDdrL{laIdx!QjM}LQ9pV{S|F&9KqV`~VW-$U?xm#jYMc|DgnR3Mr<Mp80HI>Eht6~+#eK)9Sao*o$*$;BnPY#C?SKP2^q(`&RPLbYhBLKKYg?{Wr)VM9V1c{j=hf`~U<Qt~-+WT-X;49$ww)^#5{c82Q*VESEhPxew7PuyT&IAc#jz2uf=Ho<;DvLhh)*DLrS%+emjg9E?3?Mo%YajaJa3+14hP2%VpN7`?|(G`VDsXaKlej24K+HSEGR~Ta_`+Q^=<krn<ShxK52Qi0?onaNED6q7r2sa2|_Llcn4tIeqB@{jGFXE<HX)qbdQ)Cq)bnZcw!~3ocF4doUBo%syjlm;LJREqWiHBn@EmR}dnK|nf<M{9RmOuH(><E^$AOOo>p;;HPd~RN7B+zr>MHD>p0umyEDgV_zke#MC{|hYMoro?e*T<*)-HDF>%Acjwj?eg+@Gr8Qq>KJI{45j;P~8s1uW)YWn_+b>x;~&g-xw9)4cj|<7LpQ806F~xSknhb3_aS->=t133Wp4tkkZm|DAVqhB5$DIwWEyp{opR;gxW0rn%V^S&u?KbE&H0R(<ewb@?_IpC@3LwfG*8##&$Pmg`4xo37^T^5RF(+nQm=pr%yVuPzHmIPVkWsB341uK=5d<@uNi0-ygp73MQDpr@JYm6Mz~i7NQ$!8)-WP5szn3TiqGqQKNoOXiQEX<mpE42|+b2C38YVb`xx}6FlLO<uM!thCRf|BZrrk?x6={u-L=v+4Pq5&<tW`*~CI#s4#=58%`|v)ex6t6HEL(ZQrvk=;rd&b1fq*f^n_><BQ~_TNF&MMOlo?)a!v&Xkl0H()WP$?*YsH6MpblItu0QMNRFSPk5j)Pvy~QBtQdl+@43xp+kt5ntCDR!#a}oS$v=|+?mcD@}yRWt16{;*-Xx>pN->+E>}!BH3}W4Je=b9W?NKZmjQ1^d1rDkYo}?ii#QQ+iTl#A*B$Em8M0aQSgrx@e{sy92f@v9^bN?^Z#>*-gY%bDjPfSG+&T4h@0~HhL(Rr;(9Mmh=bU|UTc^d3Vtq<k`UDq0acqkUr5NIm+()3`o5T3U&HL7U+U&15{3-U9bSr?%FDd~zoK8swfrKW~D__nI;mlfzBQY$y;lD;U3I}kw*8HI;{S2kkKA*a|+?kIC!)^Q(q1Ei(bvD<r@CTu~<nMmbw2S4j$6U)Nn@6|<k=-iv!uczpW&Lk~D4Xf%UN`0vTBY%W7faOx6sOb6>|^_O#|mr6Bxgsp;fzn?lhc5ythE$>RfC>K=GWdb`e<MuMPpeEx+$6XVBK7TA?zQ9enI((QjN4}PBA7!yY*Io5CQefE2F+(hp3dE<9O=7&S=Rn-iU_Q#S0*%j53);NFNfUTGB7)F@J~?$E#=Tad-<qFMl;Eh>)n?%ZZv*^btEi4($k<Xa_=y;_S+2D7(MUiIYllM%WTk1bHK<Y19q<?B$nR84*xqd>N5f94<saJ0b$w5w)@y0Yx@#SA<p3vJ1+-KMNsmKRjbjvqTUrCW->emtbL$Z+v$XmuV>#l>4%I#$IW;$EPc@y+$_$Z8t^vAZEsm<X=8qWC3<+--|1d%npqcZ=3`VdY9|wKwa#^R3tG}W@Do{4Yqsp=bj?7Jv*Zk_nfv3LYA~n%ZS3Ril3VmNEL0Q4bwSSVN00UCC8YQYW!&g9CxeaN1yhvB7iDR(<Xj*u>v()tsf=@)Pp_xqtK(~&lPD*QcH}2$u9=*3iMv_#IM2eRk-B}4f71l>O0i@lMkY6RX2-k;J?N7dvVQ)OBuv9C+?gx#1)?l;+m74j%Ni%g{AE|^3n|%#!SD0$7y5U62#R*_S_Q2*S=te%2%^lo(*xe*yOy&B(8wL|G2nfOpTsDPQ>;3`AIYck&xGEYB33hP*l58N`@&BjcruG#KQJz{3zK$M14@bN>>J^SK&~pX--$ZKab5p(2I45a#ubFBQafGOjp$SB=XbfWUTIIxa+~0Q-yR4z9u^eGTTxifLxD}K!i22@t+0V^gtv0nIo5*X&+8CYqIpFL5?4c&M236-!3o0{DHxBsJDVYYsWmRN6gIfr>SA6A+>RXxr@^CNN|vlA6{FVzL?NahU72J?*=&4csIb1urhA^8JK(HXQ`_=(MZK31=-J_i-ixC@BRnDTcE;DZW!~KQeips*{B_?oH9qFc92}=2IlIC{U{Fvr6tlzN78=Q(^|nm3&<}4tRWC*Yb-=y6$RhMJE!2e2QHuB8@M`&k?lb=wvc!}-`g;^R3%1f8oY@uSds{2;CU&}OdY0ZsTp#Nak#XvWszrv@Bl_h8e^R;KMR?Y$P7NYe^x)~sqW!s(;U2M7#Gme^37QE1FHk|i5941q72fN6``@f&^HIXC50~YV(NYkD%>lyEM+>lbCI>yIwqIG_Y^ST9!|vRiup_{eIE@HrGMFbdl$;S`MqoOSJX>kuZ8EppgBk;rpH{j{II?@PhVm@*H-OI$mffVy0UrKrtOQV{D1F}u%s<>>4{>BLYQ5iuWr|spJn(T|3!Z$Y&s^X-_1XJsP!0~9%>hIkBS@3Af#HnfVn?8U&K~q)d`z$R4?A6qZq^>p>vXwUsGHfJQ-65KJ0}SclF1N3qv%j?EduB^wMa;h<gu~LIJe|tYzCwCnVwt<q}6xJ>h{ScplOH;t(EPwl^%a-|44@`%>1<%3r~|3s!n#))oU}W2sD&cQXQlS{)Aw2yyn(TjmJngSXj$APCS+K%d<+S`*9=@T>s73|V`gaSK~C`WWGW(X%}8s!z0j7LW^SMOcpq+E)lG79g(H3ZM2Y>W0<2P1}8x)er-{t$3HSa7L*@^xne3sa;fYx+*MO$QlWiOyyA9ZNWq+;Y>$0YyckGipxZR6-Sv0=hnyuVkNTCl$(0O{9LN<$$3air)`k%4-_z%N*r;DnIVIP?|fN!Vp;d^#!5r=^w}t{N?f#Hg4t&v-F<#Ks$?Hr?ne#J<Fj6@^i<uGdh5`?Dh={(<<+Afn3yn(2F5p9uv#Yon>vn#%%9{ZYvhM2m3<W2_0DM<{n}c;fz1%1T}ICFhrszf%Xbs@eyZOOu2vzfeq&qfo_w&RT`V6HvTlz~@<{7NFAWqRWoLnSxFKU1Aq(&W9;pX#O2~7e!P?ySXb(4{U3g?--Mb|Fa134;tE8H%#{IhQw{K`lYp~lz))3l<TKs*Ltit^o4{9T;6|X}qDB?@`FYmCgC<Z8o>*V2OkKc{Un7DnKe$wL<pvR-O^}R(XAsKt1<{a@R3sOTEuzZ2z{4k=8@uAoCoEu+gXh1v}Y*Gr@?Fp4A*x3k>0U(VjSO*#=xTr~rOn@2+3*Y@x><#(wsqiSq7?{D8hJn8zg%h^u2{c0k{VT|VV-6vU@uorNCdWV%JXfpl-9gp^3|@v7+F;ul*rGXyt;Rt!k+*Vb{b@Stz9M%f+$@2oJS~cY2b2wucp|%$ozfzz?bAja&gi(!&TXSz!%W^tkXOrz?m86dAmLn|@(>&{autStSo0pJhpW7}IawV_{@&ClhSRXY#9i%%p}4?cLwwfqlI4g%n|+)DEaia;w0V9hQ6r7a&*0=np$Y{6D<D~#Lc!jqfZ{aN&#<aSw}LZZ_YV=mIlv-6d|71CBL&JMt5x``CW_*kg2)GctYwCtAbhZ*)(`Xn%+(tm8sshj6>jOkA+rHR;R?&-K!Ze2YV*oo8c=Y$yZhv)XY3ZlM*V-~U1?KdNf!MrwrD7f5j-{_EJOiW++`7UdH?|hM36-V1pV!k=ic0&UD4BBQ`J*5(;ti`3P@fqH}7)Jxjmn9Y#|8e>m91;jEQgQ)JAHu17X)v$lR-D1|;3f$oAA^h_L!r-vZ3vmaB!Q?K%CIy~HBld~&U=j$D9exDW#achMr|ZooWnDZCVSa#R?}Pui(hbA;e|+}Z6yj7AjM7fr)}POa&40P1OpVe3+CM~i2Ex}&gjl+p$ZZ<^*d*yui6`2^O-Xi2Fn+Rvs>-;!i)bz6oYS1{EhjP1~lqBRwJ(P<>jBqLa%_Z400_lowkv-y1@8m>D0owfG^stfiveVK%CxzQZ|xBq8m;~Us$zyA73hAwdRUTIo<Z_R3l_oCAT!i=egEwquZ4bj8$(O^jRm6WvkNvrLM4!@A2NUs>0lwpd%kBOUnnGsY2&0*E1%4@2V@Dutrd*fDWgSv$}(yA!`S^q6yANuXfhS9na&+!nq4y4w^LC44|>%5zoQ`|E8N5ar+9XlL8Z7>e3Rvfr$7^^1r!IV}Wsn_XFGq$=O{3k8DXY28iP@nE_v{+nJvEKjC=WqMd`7`J&3$|tOTm*qKXe6n+_4+xZZrO7aR9n%u6^5Jm+zQ+?{{vsjmUBMn4FC9?0&k{DgjlDlC7bFnofzC7)!_xF>dqi6m9qhiIO~HD^8Y2wCSIJwg6hE~+`H)ALyCNgt&f}M3STWE42k26%-CfSQBD>Pb$l<`Sv?U)-}eMB>52CK;$m7zQr{>s#;H=27q0Nj=IAIZ&sQ&p$EcBY2@#&-`|^14?RD|(+sL#!)ED3v>hU4Gpv@qkZ@78lXve#Js!5LPH8_gM%N1D-pqY?3EU1V+wSy``2w#7z``HFHr5jBvFI7)5W}1dLE9e}i19w^;EvO(21mX!#Y?uVy#GQ>SM>d3%nKySERHT5WK}hVPd7R88M8Yc4Z8WN2Mg|y$ZP50<%AHzXBy{P2mmsGqZF7BRRkT?waNH~zUWYe5&7RVZma{>DSZ{4b8X*p4j$hg7B_G6TRNu4;W2`n$T@9C~C$o{<+ewEj5cN*wv9VZ;W6w+zMoDllIoK0H(&)MCkIhcty6lH4?a{KYUB8B|fdt(txF4TtOeOOa9@3D9XUXymOk$8;W@!aNDO6RPTzdJ%;#pC@X-jzFt#;p_js@r8_{m;ob)4;!h8uX4&lobTj_Y$l`;G_;A_rQ+0;vtivNIBopZC$mryl2bWZWp9_mKld5@<s)gOV^<>CkV7WRX#7Kpv%+;Z(AP1}U3;OUx<j%`}M2Xgy`5>4|aRP7|B0me$$jq=~)TeT+jg^g`u>lGik`Sl{N?dZ?!ypGQg0gj%TDU2_isnmXv%CuM-DYFu`QmHchSLTD$aLocZg(z)E3ZJ*_6+QHB}MjCRV>iU6z?p-kK#FtB-xlcdg)m_XhN}d_*I1ve(k0FV`X|H@f;&+Ya@2K(%6iL^Czr&BrH4<k#lM1#}=TMftt!EQ{J9+wANUJ3|&*Q|t(Ph{jt~I*unZ#VTbgUe7V_tu7Hhpk1@%jexR5{%Xf+z5h`^mSM+;3t?^(@R<(n$KgR}9$)nkbrMbLu?QD%6sN#8ayImEJqW$|SskXzp3Z#W56;Jt|WYdvl$o`Kx+1Sh>gZ75gle-jq4br<`S=cJpS=QnmPAijhl8l7D7M+^6U8FCCS-iIGr8S9Sp(zb@%4vG$Jrlmw|bl$fa_&*2n|Z^n0hsfRkd$eEP!RWUQMh4pH8P20-5ubrh_X3|sl1&Ni8i!3H_^Ln**u4-GFzKa83_M7nSYjl?8*GHSs)*XmPD0!+>FCN|p&u*z<B}~`=h4`$>9&as`kwWCV{oJ?0Zm1ZUa<2vP6YJ}WF~yWvY6Un;rmT+9`m9t|TcYa{uPU_%n0$~V03G<3e($oX&Qh#zX#oOMVZd30UuG$u)A1QaApyELcTZMx1@}y1uJ1p=aCraw(qx_pur6h-NbNwu8k0U-a0em@T9yLy07cR5vha(%o2=-e`7_2z{kP+9Am}%hpehFX*|0O;bs(%&+w$MEQpnZeb+uw^QXM|d={uZ$27OVQUr3vCDEDV$20-&!TifBq(rG^+rP*TlwYtCU3qa4dLZ8T$^KWC=feg7?gs4zyq1aqW!LgLyy*ewuYlMh!61-pGx(O+qm8W;-tfK|j%@`p<S}6{bG(x0Ao4Fk%T6oHui&e6wu(P8^14bxog(YHeuI_&stz5_9LnK~~HrvdJ=R(PBxjG`+RA6=gTs4E31m596_F(bbaFWP}c%N4uUVJFtZMZbYvPaq?)NMh?@iEnALIfF*a05KkReN@$?Ox}%9Gf2pvTpdBfzu=Qn9o)p)4RR1KykJVWXes2NZFS{a0EfoQd?{ddW(~sL>w2#J=`Eo6&&0q888R%7fG6NGb|a+DVV5TtF?=>Ki5AHSiJiQzhwAz+SRamKa|2SQZX(X(5H_fw4Sg1zD5oFuBo!Q&Qv=SK7(K3(KG^`Mst14e<KFkihbLUT>Yy)HdH@y+WMZ_=MOsd5Vaap*w)!H$CmxIEW7>Y*d*JmY#w}VsZ2M)>PgBgp`a({9t8>=&&nohwcfn{P(8~wS5E7H;%EG+-~5-n`O&CF;hN|~4!VtCsbBO&-oET!OKqxX;a+)3r2C>2`_ydsOYGVlPYYdX7JGK+?EIyn^KascDvHucIV9<F<XdSTGPHO6uqa-2OEe^kC<RtF5kt;d%$$d$R(qPG)VSPuC8ih+NkI{%bur{bQLpGJcivQ7r!kY<&_to7IfJcXhE$o6jcNU|`!RtP_cPHH<({ej)H`dARw>x#D2<3u#mb^2tA+O;>H2GMvXI1xx8{lnQJ!U9m@p=jOyGql79}7`5YWVu!lXfC(z6|rwDsesLKq1$Cj#}GjwR`?>Qgb-!#Wb9CsX7~M~Tz=&asn?C)-i0Gdgn9pCsM2l<of;<jhfp6)Lf;ow_>473_-3$x6_E8Qbq#FKfNqqib8t9!uJ%pd8L=m}CHH<YKVDy6$*#0|$VSB(-7|!EyKst&$)hTI^G(yB-f_s7v$?w>6Gd0tJHOgZExXDnvvbqw8DoC-EfV{R1$Oh8IX-#n4%7@<sAqF1D$XhR1%%Xx4O}yEAEmGyR{TKkp?c9p7HE=dimd1|LG;Eh1Cd$F-nO{BabQ`ys;OaEf*fri}QbN!kCg!LbwrR%GPWP)p$tejGjVF3LnlsCAU<_*IL*VRyKTDK3iXypx17Fdgf)qrw#t&$v!~xQ-CvDL3Q(iAZ_CPNYdz5bj1-rTgGHQ9=)AlstS*DR=SIT}*Trz1>A%cTv<`ymuF~-OXM9J_BJopT3ed_vg~J8@~}jMZhbohtw`!cRFHI#(I**d!y)pu8(nxfV~M$K?|38z>SZv`*Acb$$2K3dX<x?g|*rlG!pM3s+f+XdheiYhh0a{FIL#)6w5t}=O2!=?~EvZ^mX{<P{ZW<ddQ^2fALKOAO3MKBFS|CI_5i`3^%$!Y$NW5=#?u5QU+VX?qmlRt*~)Vc^Rqg%GrrQPKQK8JLJ`kE&^w%TWv1mkOg(naTc)ocwPdBe90;Ellf(J(!mYLTA7)qlgHj@$v)P6D{iN0?g@~cfj`nC1QjVEYZ!LYo_n%G*4*bVRpCnIu&udA4qKC>u?jn8?r|fX>ACm(W=Li-f*e4^@5z3b=l<lFM7U*>k@{<j*xIUl3!bue84k_)3-FY=V&{qY>~!}BDNRc{rF^1-AFRawW9}hd($QCz^!O_G^rqk;XQc>q5EGomK!#59-A6Ku@tCMF`;i}(=vjX#i;*SQ8^$WB@JO+lEgr~O485c#i$Q99U&&(7!;+0dlOD6AD6}Y9&UyTRG}QEvBW`ELkh$>`V7KiH*&n*ML2AY8>kt0=t^JfJRXB~wSZl#e#o$YZ5i4FuW{Y(H^o=hjcD9lIkxmAdbj%kHcZ3Wwc&#mdVF?H7mUAG(Ui$Sz6`7JzUPxi@#LLm)rAGS+&)-`^_B3`VW58jzmTk_R9F3=uWTpv&dI$|D`t+;ad(br%?q~m&kI5eiYP!@^P|8epw-#|ZTaD(AYk`6dBO1IHtdG$dnS3P!9xQBxu4Se#ba#!E_a(&!+wxG*CT7gC6nHfBWZ-(~qFGYHe(^ki6xV$*Tn_ZM=80S9qIOS30ZK;$<V|dwXeVAH4zQN*CHp_VtXd+#;!D@sx7#0&;Fu;XEoZ5uER~AIUaTfGFaue_P=uPM=MQcxBh?*i;87hwuo2V8V*T?UC4!mnZ5)+_b-Nl2**u~cZkX8TSJ}&|>W4D?P_!eiK1#w%`;z%D&dGE5W<%MdXO2Z8G}ken>+h>eViCW7zc1<UwKHuV4(FJ;38}>W44Nyh#u>Ve7uN{J(a7GL9lUX#SY-e?QdJU)3>uUj|B}*;iX4<tg79LAUbKB-iSeI5Z}`=JAY<R>Y6x}G0C;yM+jb4($C#En?OaOU`CeATId-HenRR;d_#_KG<COUG5T!onAD6LB^cY@*_m;VR;Jig>;M|;#4)vA$%CT916zGM0HpE$cUl8X#s0GY|_-R2yLo<DtiMvWMJ{@7^y~51l=dLi714TtV!V23XYW#S!84t+a!@ZQx?<9&e*Y^Q^uJnHaH+LE>)g2n(?AUwuK_QW&<z>Dbcu*V)Adyr3cLfSV3z+HfM5E8qxXyQ~N>9M6jT#L?`6xgt;v5M<J8*;1V_N@LA=gxC&8Q}u8Xie(>dBsxP%|bwLX$1t*BUEQ>{+mWm0Y_}-D>GK`%Qm3h}FLFg%R-7wno4OqFY~m0T<(hrgKLejahXyz3Hu&R)R6{yie#<jR5_kRw6MHYP2rK7$1v;@=UR0SKK>&`rME2pPhz}7Z<yW56Z?Z#vgTYnLO-31h1H+$;QX7;c<-DcM6-Abizyh!qN+d#Us}zV{!ioJ2nA}@lLbbj;^h@DbLHr{m>%oktj(LOL=%{sB0S~BC%iSTBOnscNiqmRRVqhR#OYN@+T4~M2O{MDu0rGGWp;B2{v$8ks%^p-K`rdG5fUbiT<xQ_7gSACX7Be^+Tozz)25>Dg=`+y>;S}Ka}%NmZ2TbKzbU8-j0gr9u>#{#S!SmRd*#Yoy1wE*x2;A)m@3gZngt~+d?KU1y^<3h>6pF(^9fY)krA(YG@S-WD2@+<!MJjOM%HKdmL%3F^9=%xhEOn=tNtrEO!|227W4zD)Ut|<YPr_rb<S^xMoCPuam^Gw)Vslo?DZRJ|;$p0-p`QvN&3^Jiv`^6}^F|YmOGNuxt#o_EE@Jl$Og)LYQGn=90sLZc?lJ?~c*s0V?i7?!4{VSe*LEy_7YFgA_e^?<=nK>`}yp(`^MM2M0QJRaIzU9MBDM{v|pMMx_`iDjS2)7Fvy}yv>kDZDUey8xwKc7>C?8ZDSbUXbASHwd#DXLABI_%c4er0;PI-Io|wDIr5TnDT->zc7C~^v|pOWS@d$acWPcHDw&NHZOq>6n>YA9WdD$Xq)eaHj}w}mN>F3T&q4R2G?R4nWx61yWqlZPpa=&Lrf*&EE4WNa>dyzGp`tp2;ilLTojct;wj<9QpiW2Y!Nm8{mRe{?a`bP(n1WPnmI5>Wu|)Qy{e_Z&bd6+>nmyw`pqflBdx2Wi<DkWizoh~p5G<u5_Q#4f5@v~v>2S-)$b4=bch$*F8Ei|*kt5IHOzxKb`!2^oxza;N_dV&ckSo8L6tM%XQ;YNgb1pYGpqJ{xvwj9?X?#mH3T@lup#mXIHhCu;U+VbjseegiEIH4tRm4ta&+<OaqWJyUM8cbQu#`(~&g4*YCPtT2QV|(L$~z*dNEt)q9Vw~!6TBsgpZ?BOPrVDpP1}_jCyq=>)Id^PUq7+vWVG79OZo$$^sZ%3aOR}VA}MZbJIUJLzb+IWn03^lCi8&Qt_HM7t|LjeKl1KkU109XLJhrC@0Od}J4td#7q?p6n1v4)y%~#sc%JXdZ<f4;q-kVm{|u`O;Ge04;v$i=LA@;f6MO1ZST3%&U9Nu;--_p%&I>O}DZ4^%UhJJ`+R6xjun~^H2vhxfv>k>wAl`rLeBtn1xQ8X~&X?VriKrpAd%=YA9VY^K#_cP`z{{hKcdvTmP2|Xqin-0V{DY3SSugqg(A8+{t+zMNlfV4qUHtb?re1m`"

N=1200
BG=(20,20,20); GRID=(34,34,33)
PANEL=(28,28,30); EDGE=(52,52,58)
GOLD=(245,214,142); GOLDT=(248,220,154)
TXT=(238,233,220); DIM=(178,172,158); MUTED=(196,186,166)
SKY=(126,188,236)

LED = None
MONO = None

def _load_atlases():
    global LED, MONO
    if LED is None:
        LED = json.loads(zlib.decompress(base64.b85decode(ANTON_LED_ATLAS_B85)))
        MONO = json.loads(zlib.decompress(base64.b85decode(GEIST_MONO_ATLAS_B85)))

class Canvas:
    def __init__(s):
        s.buf=bytearray(bytes(BG)*N*N)
    def blend(s,x,y,col,a):
        if a<=0 or x<0 or y<0 or x>=N or y>=N: return
        i=(y*N+x)*3
        if a>=1:
            s.buf[i:i+3]=bytes(col); return
        b=s.buf
        for k in range(3):
            b[i+k]=int(b[i+k]+(col[k]-b[i+k])*a+0.5)
    def dot(s,cx,cy,r,col,alpha=1.0):
        x0,x1=int(math.floor(cx-r-1)),int(math.ceil(cx+r+1))
        y0,y1=int(math.floor(cy-r-1)),int(math.ceil(cy+r+1))
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                d=math.hypot(x+0.5-cx,y+0.5-cy)
                cov=min(1.0,max(0.0,r+0.5-d))
                if cov>0: s.blend(x,y,col,cov*alpha)
    def rect(s,x0,y0,x1,y1,col):
        for y in range(max(0,int(y0)),min(N,int(y1))):
            i=(y*N)*3
            for x in range(max(0,int(x0)),min(N,int(x1))):
                s.buf[i+x*3:i+x*3+3]=bytes(col)
    def rrect(s,x0,y0,x1,y1,r,fill=None,outline=None,w=1.5):
        for y in range(max(0,int(y0)-2),min(N,int(y1)+2)):
            for x in range(max(0,int(x0)-2),min(N,int(x1)+2)):
                px,py=x+0.5,y+0.5
                qx=min(max(px,x0+r),x1-r); qy=min(max(py,y0+r),y1-r)
                d=math.hypot(px-qx,py-qy)-r
                if fill is not None:
                    cov=min(1.0,max(0.0,0.5-d))
                    if cov>0: s.blend(x,y,fill,cov)
                if outline is not None:
                    cov=min(1.0,max(0.0,w/2+0.5-abs(d)))
                    if cov>0: s.blend(x,y,outline,cov)
    def png_bytes(s):
        raw=bytearray()
        for y in range(N):
            raw.append(0); raw+=s.buf[y*N*3:(y+1)*N*3]
        def chunk(t,d):
            return struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d)&0xffffffff)
        return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',N,N,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(bytes(raw),9))+chunk(b'IEND',b'')

def lerp(a,b,t):
    return tuple(int(round(a[k]+(b[k]-a[k])*t)) for k in range(3))
STOPS=[(0.0,(236,206,140)),(0.45,(226,160,170)),(0.75,(190,140,200)),(1.0,(126,170,230))]
def iridescent(t):
    t=min(1,max(0,t))
    for (t0,c0),(t1,c1) in zip(STOPS,STOPS[1:]):
        if t<=t1: return lerp(c0,c1,(t-t0)/(t1-t0))
    return STOPS[-1][1]

def led_width(text,pitch):
    _load_atlases()
    g=LED['glyphs']; ppe=LED['pitch_per_em']
    w=sum(g.get(c,g['?'])[0] for c in text)*pitch
    return w

def led_text(cv,text,x,top,size,color,glow=0.5,ratio=9/240):
    """Draw Anton LED text. size = em px. top = top of glyph box (grid origin). Returns (width, height)."""
    _load_atlases()
    g=LED['glyphs']; pitch=size*ratio
    rad=pitch*0.39
    pen=x
    dots=[]
    for ch in text:
        adv,grid=g.get(ch,g['?'])
        for i,row in enumerate(grid):
            for j,v in enumerate(row):
                if v=='1':
                    dots.append((pen+(j+.5)*pitch, top+(i+.5)*pitch))
        pen+=adv*pitch
    width=pen-x
    if glow:
        for cx,cy in dots:
            t=(cx-x)/max(width,1)
            col=color(t) if callable(color) else color
            cv.dot(cx,cy,rad*2.1,col,0.10*glow)
            cv.dot(cx,cy,rad*1.5,col,0.16*glow)
    for cx,cy in dots:
        t=(cx-x)/max(width,1)
        col=color(t) if callable(color) else color
        cv.dot(cx,cy,rad,col,1.0)
    return width, LED['rows']*pitch

_MCACHE={}
def mono_glyph(w,ch):
    _load_atlases()
    key=(w,ch)
    if key not in _MCACHE:
        W=MONO['weights'][str(w)]
        x0,y0,gw,gh,data=W['glyphs'].get(ch,W['glyphs']['?'])
        if gw==0:
            _MCACHE[key]=(0,0,0,0,None)
        else:
            by=base64.b85decode(data)
            vals=[]
            for b in by:
                vals.append((b>>4)*17); vals.append((b&15)*17)
            _MCACHE[key]=(x0,y0,gw,gh,vals[:gw*gh])
    return _MCACHE[key]

def mono_width(text,size,w=500):
    _load_atlases()
    return len(text)*MONO['weights'][str(w)]['adv']*size/MONO['px']

def mono_text(cv,text,x,y,size,col,w=500,anchor='la'):
    """y is top of em box for anchor ending in a; baseline = y+asc*scale. anchor: l/m/r + a/m."""
    _load_atlases()
    scale=size/MONO['px']
    W=MONO['weights'][str(w)]
    tw=mono_width(text,size,w)
    if anchor[0]=='r': x-=tw
    elif anchor[0]=='m': x-=tw/2
    asc=W['asc']*scale
    top=y if anchor[1]=='a' else y-asc/2
    adv=W['adv']*scale
    for n,ch in enumerate(text):
        x0,y0,gw,gh,vals=mono_glyph(w,ch)
        if vals is None: continue
        gx=x+n*adv+x0*scale; gy=top+y0*scale
        # area sampling: for each dest pixel, average source coverage
        dx0=int(math.floor(gx)); dy0=int(math.floor(gy))
        dx1=int(math.ceil(gx+gw*scale)); dy1=int(math.ceil(gy+gh*scale))
        for dy in range(dy0,dy1):
            sy0=(dy-gy)/scale; sy1=(dy+1-gy)/scale
            for dx in range(dx0,dx1):
                sx0=(dx-gx)/scale; sx1=(dx+1-gx)/scale
                acc=0.0; area=0.0
                for sy in range(max(0,int(math.floor(sy0))),min(gh,int(math.ceil(sy1)))):
                    wy=min(sy1,sy+1)-max(sy0,sy)
                    if wy<=0: continue
                    for sx in range(max(0,int(math.floor(sx0))),min(gw,int(math.ceil(sx1)))):
                        wx=min(sx1,sx+1)-max(sx0,sx)
                        if wx<=0: continue
                        acc+=vals[sy*gw+sx]*wx*wy; area+=wx*wy
                if area>0 and acc>0:
                    cv.blend(dx,dy,col,min(1.0,acc/area/255.0))
    return tw

def background(cv):
    for i in range(68):
        for j in range(68):
            cv.dot(8+16*j+0.0, 8+16*i+0.0, 1.7*1200/1080, GRID)

def wrap_code(code, per):
    return [code[i:i+per] for i in range(0,len(code),per)]

def summary_rows(profile, flags, changes_output, include_hw):
    rows=[]
    rows.append(('Engine', str(profile.get('engine','llama.cpp'))))
    q=profile.get('quant_label')
    size=profile.get('size_gib')
    if profile.get("descriptive"):
        arch = profile.get("architecture") or profile.get("workload")
        if arch:
            wl = str(arch)
        elif q:
            wl = str(q) + " weights"
        else:
            wl = "descriptive profile"
        rows.append(('Workload', wl))
    else:
        wl = ('MoE model' if SP.is_moe_profile(profile) else 'Dense model')
        if q: wl += ', ' + str(q) + ' weights'
        rows.append(('Workload', wl))
    rows.append(('Context', '{:,} tokens'.format(int(profile['context_length']))))
    if not profile.get("descriptive"):
        if SP.has_cpu_moe_split(profile):
            _,eg,ec=SP._layer_split(profile)
            rows.append(('Layers', '%d MoE expert layers on CPU' % ec))
        else:
            rows.append(('GPU layers', str(profile.get('gpu_layers'))))
        rows.append(('Load mode', str(profile.get('load_mode'))))
        rows.append(('KV cache', 'K %s, V %s' % (profile['kv_cache_k'], profile['kv_cache_v'])))
    if profile.get('memory_cap_gib') is not None:
        rows.append(('Memory cap', '%g GiB' % float(profile['memory_cap_gib'])))
    if profile.get("descriptive"):
        rows.append(("Profile", "descriptive, not applied"))
        for key, label in (("model", "Model"), ("prefill_step", "Prefill step"), ("draft", "Draft"), ("block", "Block"), ("reuse", "Reuse")):
            if key in profile:
                rows.append((label, str(profile[key])))
        if "cold_ttft_s" in profile:
            rows.append(("Cold TTFT", "%s s" % profile["cold_ttft_s"]))
        if "warm_ttft_s" in profile:
            rows.append(("Warm TTFT", "%s s" % profile["warm_ttft_s"]))
        if "peak_gb" in profile:
            rows.append(("Peak memory", "%s GB" % profile["peak_gb"]))
        if "decode_tps" in profile:
            rows.append(("Decode", "%s tok/s" % profile["decode_tps"]))
        if "agreement" in profile:
            rows.append(("Agreement", str(profile["agreement"])))
    if profile.get('ssd_streaming'):
        rows.append(('SSD streaming', 'on'))
    if profile.get('opt_in_flags'):
        rows.append(('Opt-in flags', ', '.join(profile['opt_in_flags'])))
    if include_hw and isinstance(profile.get('hardware'), dict):
        h=profile['hardware']
        gpu_name = h.get('gpu_name','GPU')
        if gpu_name.startswith('NVIDIA GeForce '):
            gpu_name = gpu_name[len('NVIDIA GeForce '):]
        ram_text = "unknown RAM" if h.get("ram_gib") == "unknown" else ("%.1f GiB RAM" % float(h.get("ram_gib", 0)))
        rows.append(('Hardware', '%s, %.1f GiB VRAM, %s, %s' % (gpu_name, float(h.get('vram_gib',0)), ram_text, h.get('os_name',''))))
    return rows

def default_headline(profile):
    workload = "MoE" if SP.is_moe_profile(profile) else "Dense"
    line1 = profile.get("engine", "llama.cpp") + " " + workload
    ctx = int(profile["context_length"])
    ctx_text = "%dK ctx" % (ctx // 1024) if ctx >= 1024 and ctx % 1024 == 0 else "%d ctx" % ctx
    line2 = profile.get("quant_label") + ", " + ctx_text if profile.get("quant_label") else "offline build recipe, " + ctx_text
    return (line1, line2)

def headline_lines(profile, card_title=None, promo=False):
    if promo:
        return ("Share this build", "as one offline code")
    if card_title is not None and str(card_title).strip():
        t = str(card_title).strip().replace("\u2014", "-").replace("\u2013", "-")
        if "|" in t:
            a, b = t.split("|", 1)
            return (a.strip(), b.strip())
        if len(t) > 18 and " " in t:
            spaces = [i for i, ch in enumerate(t) if ch == " "]
            i = min(spaces, key=lambda k: abs(k - len(t) / 2))
            return (t[:i].strip(), t[i + 1:].strip())
        return (t, default_headline(profile)[1])
    return default_headline(profile)

def render(code, profile, flags, changes_output, include_hw, card_title=None, promo=False):
    cv=Canvas(); background(cv)
    # top bar
    mono_text(cv,'SAINT',48,30,36,GOLDT,700,'la')
    mono_text(cv,'v0.2.0',1152,32,26,MUTED,500,'ra')
    mono_text(cv,'github.com/jinzurei/saint-inference-tuner',600,36,20,MUTED,500,'ma')
    # headline
    h1,h2=headline_lines(profile, card_title, promo)
    size=150
    while led_width(h1, size*9/240) > 1104 and size > 40: size-=2
    w1,_=led_text(cv,h1,48,92,size,lambda t: GOLD,glow=0.9)
    size2=84
    while h2 and led_width(h2, size2*7/128) > 1104 and size2 > 30: size2-=2
    if h2:
        led_text(cv,h2,48,92+size*0.80+18,size2,lambda t: iridescent(min(1,t)*0.9),glow=0.6,ratio=7/128)
    # panels
    py0,py1=392,884
    cv.rrect(48,py0,724,py1,18,fill=PANEL,outline=(120,104,64),w=1.6)
    cv.rrect(748,py0,1152,py1,18,fill=PANEL,outline=(70,66,80),w=1.6)
    led_text(cv,'Build',76,py0+26,58,lambda t: GOLD,glow=0.6)
    rows=summary_rows(profile,flags,changes_output,include_hw)
    y=py0+100
    step=30 if len(rows)<=8 else 27
    for k,v in rows:
        mono_text(cv,k,78,y,20,DIM,500,'la')
        if 290+mono_width(v,16,700) > 706:
            vsize=21
            while 215+mono_width(v,vsize,700) > 706 and vsize > 13: vsize -= 0.5
            mono_text(cv,v,215,y,vsize,TXT,700,'la')
        else:
            vsize=21
            while 290+mono_width(v,vsize,700) > 706 and vsize > 11: vsize -= 0.5
            mono_text(cv,v,290,y,vsize,TXT,700,'la')
        y+=step
    fy=py1-112
    mono_text(cv,'Flags',78,fy,19,DIM,500,'la')
    ftxt=' '.join(flags)
    fsize=18
    while 146+mono_width(ftxt,fsize,500) > 706 and fsize>11: fsize-=0.5
    mono_text(cv,ftxt,146,fy+1,fsize,(226,220,206),500,'la')
    if changes_output:
        note='Output note: opt-in settings present (changes output).'
        ncol=(232,139,181)
    elif SP.has_cpu_moe_split(profile):
        note='Stock weights and f16 KV; CPU MoE placement can change output.'
        ncol=DIM
    else:
        note='Stock weights and f16 KV.'
        ncol=DIM
    if 78+mono_width(note,18,500) <= 706:
        mono_text(cv,note,78,py1-80,18,ncol,500,'la')
    else:
        if '; ' in note:
            i=note.index('; ')+1
            l1=note[:i]; l2=note[i+1:]
        else:
            mid=len(note)//2
            sp=note.find(' ',mid)
            if sp==-1: sp=note.rfind(' ',0,mid)
            l1=note[:sp]; l2=note[sp+1:]
        s1=18
        while 78+mono_width(l1,s1,500) > 706 and s1 > 11: s1 -= 0.5
        s2=18
        while 78+mono_width(l2,s2,500) > 706 and s2 > 11: s2 -= 0.5
        mono_text(cv,l1,78,py1-92,s1,ncol,500,'la')
        mono_text(cv,l2,78,py1-70,s2,ncol,500,'la')
    priv=('Hardware summary included by opt-in. No paths, usernames or hostnames.' if include_hw
          else 'Privacy-first: no PC specs, paths, usernames or hostnames.')
    psize=18
    while 78+mono_width(priv,psize,500) > 706 and psize > 11: psize -= 0.5
    mono_text(cv,priv,78,py1-50,psize,DIM,500,'la')
    # QR
    m=SP.qr_matrix(code, ecc='L')
    n=len(m); quiet=4
    box=356
    mod=box//(n+2*quiet)
    side=mod*(n+2*quiet)
    qx=748+(404-side)//2; qy=py0+30
    cv.rrect(qx-6,qy-6,qx+side+6,qy+side+6,10,fill=(255,255,255))
    for r in range(n):
        for c in range(n):
            if m[r][c]:
                x=qx+(c+quiet)*mod; yy=qy+(r+quiet)*mod
                cv.rect(x,yy,x+mod,yy+mod,(16,16,16))
    mono_text(cv,'Scan to import',950,qy+side+30,22,TXT,700,'ma')
    mono_text(cv,'saint import <code or QR>',950,qy+side+60,18,DIM,500,'ma')
    # code strip
    sy0,sy1=904,1112
    cv.rrect(48,sy0,1152,sy1,18,fill=(16,16,17),outline=(120,104,64),w=1.6)
    mono_text(cv,'SAINT1 CODE  (copy and paste)',76,sy0+18,19,GOLDT,700,'la')
    lines=wrap_code(code,74)
    if len(lines) > 3:
        per = -(-len(code)//4)
        lines=wrap_code(code, per)
    if len(lines) <= 3:
        csize=24; cstep=34
    else:
        csize=20; cstep=27
    while 76+mono_width(max(lines,key=len),csize,500) > 1124 and csize > 11: csize -= 0.5
    yy=sy0+52
    for ln in lines:
        mono_text(cv,ln,76,yy,csize,(245,240,228),500,'la')
        yy+=cstep
    mono_text(cv,'Import on another machine: saint import <code or QR>   |   Zero network, nothing applied.',76,sy1-34,18,DIM,500,'la')
    mono_text(cv,'Made with Saint v0.2.0, the Ascend Update',600,1140,20,MUTED,500,'ma')
    return cv.png_bytes()

def render_descriptive_card(profile, card_title=None):
    """Render a descriptive-only card with no QR and no SAINT1 import code."""
    cv = Canvas(); background(cv)
    mono_text(cv, 'SAINT', 48, 30, 36, GOLDT, 700, 'la')
    mono_text(cv, 'v0.2.0', 1152, 32, 26, MUTED, 500, 'ra')
    mono_text(cv, 'github.com/jinzurei/saint-inference-tuner', 600, 36, 20, MUTED, 500, 'ma')
    h1, h2 = headline_lines(profile, card_title, False)
    size = 150
    while led_width(h1, size * 9 / 240) > 1104 and size > 40:
        size -= 2
    led_text(cv, h1, 48, 92, size, lambda t: GOLD, glow=0.9)
    size2 = 84
    while h2 and led_width(h2, size2 * 7 / 128) > 1104 and size2 > 30:
        size2 -= 2
    if h2:
        led_text(cv, h2, 48, 92 + size * 0.80 + 18, size2, lambda t: iridescent(min(1, t) * 0.9), glow=0.6, ratio=7 / 128)
    py0, py1 = 392, 1008
    cv.rrect(48, py0, 1152, py1, 18, fill=PANEL, outline=(120, 104, 64), w=1.6)
    led_text(cv, 'Build', 76, py0 + 26, 58, lambda t: GOLD, glow=0.6)
    rows = summary_rows(profile, [], False, False)
    y = py0 + 108
    available = (py1 - 36) - y
    step = 36 if len(rows) <= 12 else max(26, available // max(len(rows), 1))
    for k, v in rows:
        mono_text(cv, k, 78, y, 22, DIM, 500, 'la')
        vsize = 22
        while 320 + mono_width(str(v), vsize, 700) > 1120 and vsize > 12:
            vsize -= 0.5
        mono_text(cv, str(v), 320, y, vsize, TXT, 700, 'la')
        y += step
    notice = "Descriptive profile only. Measured on contributor hardware, not an importable runnable code."
    nsize = 20
    while 76 + mono_width(notice, nsize, 500) > 1124 and nsize > 12:
        nsize -= 0.5
    mono_text(cv, notice, 76, 1032, nsize, DIM, 500, 'la')
    mono_text(cv, 'Made with Saint v0.2.0, the Ascend Update', 600, 1140, 20, MUTED, 500, 'ma')
    return cv.png_bytes()


def render_share_card_png(code, profile, flags, changes_output, include_hardware=False, card_title=None, promo=False):
    """Return a 1200x1200 PNG share card (bytes) for a SAINT1 code."""
    if profile.get("descriptive"):
        return render_descriptive_card(profile, card_title=card_title)
    return render(code, profile, flags, changes_output, include_hardware, card_title=card_title, promo=promo)

def default_card_path(directory="."):
    candidate = os.path.join(directory, "saint-share-card.png")
    if not os.path.exists(candidate):
        return candidate
    n = 2
    while True:
        candidate = os.path.join(directory, "saint-share-card-%d.png" % n)
        if not os.path.exists(candidate):
            return candidate
        n += 1

def write_share_card(path, png_bytes):
    if path is None:
        path = default_card_path(".")
    if os.path.isdir(path):
        path = default_card_path(path)
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(png_bytes)
    return os.path.abspath(path)

def card_lines(profile, flags, changes_output, include_hardware=False, card_title=None, promo=False):
    lines = []
    for h in headline_lines(profile, card_title, promo):
        if h:
            lines.append(h)
    for k, v in summary_rows(profile, flags, changes_output, include_hardware):
        lines.append(k)
        lines.append(v)
    lines.append('Flags')
    lines.append(' '.join(flags))
    if changes_output:
        note = 'Output note: opt-in settings present (changes output).'
    elif SP.has_cpu_moe_split(profile):
        note = 'Stock weights and f16 KV; CPU MoE placement can change output.'
    else:
        note = 'Stock weights and f16 KV.'
    lines.append(note)
    if include_hardware:
        priv = 'Hardware summary included by opt-in. No paths, usernames or hostnames.'
    else:
        priv = 'Privacy-first: no PC specs, paths, usernames or hostnames.'
    lines.append(priv)
    return lines
