x=rand(1,'single');
a=0;
for i = 1:10000
tic;
c=1.1439*x-0.1695*x^3+0.0301*x^5;
b=toc;
a=a+b/10000;
end
disp(['rational:',32,num2str(a)]);

x=rand(1,'single');
a=0;
for i = 1:10000
tic;
c=1.7159*tanh(2/3*x);
b=toc;
a=a+b/10000;
end
disp(['tanh:',32,num2str(a)]);