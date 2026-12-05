csrn_mean_relative_errors = zeros(max_number_of_training_samples,1);
mlp_mean_relative_errors = zeros(max_number_of_training_samples,1);
csrn_mean_absolute_errors = zeros(max_number_of_training_samples,1);
mlp_mean_absolute_errors = zeros(max_number_of_training_samples,1);

for number_of_training_samples = 21:-1:1
    for subtrial_per_sampling = 1:number_of_subtrials_per_sampling
            
        csrn_mean_relative_errors(number_of_training_samples) = csrn_mean_relative_errors(number_of_training_samples) + csrn_relative_error{number_of_training_samples,subtrial_per_sampling}/number_of_subtrials_per_sampling;
        mlp_mean_relative_errors(number_of_training_samples) = mlp_mean_relative_errors(number_of_training_samples) + mlp_relative_error{number_of_training_samples,subtrial_per_sampling}/number_of_subtrials_per_sampling;
    
        csrn_mean_absolute_errors(number_of_training_samples) = csrn_mean_absolute_errors(number_of_training_samples) + csrn_absolute_error{number_of_training_samples,subtrial_per_sampling}/number_of_subtrials_per_sampling;
        mlp_mean_absolute_errors(number_of_training_samples) = mlp_mean_absolute_errors(number_of_training_samples) + mlp_absolute_error{number_of_training_samples,subtrial_per_sampling}/number_of_subtrials_per_sampling;
    end
end
close all;
figure(1);
plot(csrn_mean_absolute_errors,'b');
hold on;
plot(mlp_mean_absolute_errors,'r');

xlabel('number of input power samples');
legend({'CSRN','MLP'});
ylabel({'estimation normalized error','averaged over 10 trials'});
title({'CSRN vs. MLP Power Estimation','given Randomly Sampled Power Grid'});
%yticks([.10,.20,.30,.40,.50]);
%yticklabels({'10%','20%','30%','40%','50%'});

figure(2);
plot(csrn_mean_relative_errors,'b');
hold on;
plot(mlp_mean_relative_errors,'r');
xlabel('number of input power samples');
legend({'CSRN','MLP'});
ylabel({'estimation error','averaged over 10 trials'});
title({'CSRN vs. MLP Power Estimation','given Randomly Sampled Power Grid'});

