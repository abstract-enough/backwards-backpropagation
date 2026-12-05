addpath('../trainers/bp');

number_of_recurrent_units = 6;

[csrn_training, csrn_testing, csrn_training_min, csrn_training_max, mlp_all] = get_data();

grid_size = [size(csrn_training, 1), size(csrn_training, 2)];
number_of_grid_locations = prod(grid_size);

number_of_mlp_validation_samples = 3;
min_number_of_testing_samples = 1;
max_number_of_training_samples = ...
    number_of_grid_locations - ...
    (number_of_mlp_validation_samples + min_number_of_testing_samples);
number_of_subtrials_per_sampling = 10;


csrn_absolute_error = cell(max_number_of_training_samples, number_of_subtrials_per_sampling);
csrn_relative_error = cell(max_number_of_training_samples, number_of_subtrials_per_sampling);
mlp_absolute_error = cell(max_number_of_training_samples, number_of_subtrials_per_sampling);
mlp_relative_error = cell(max_number_of_training_samples, number_of_subtrials_per_sampling);

% parpool(10);
for number_of_training_samples = 15%21:-1:1
    disp(number_of_training_samples);
    %parfor subtrial_per_sampling = 1:number_of_subtrials_per_sampling
    for subtrial_per_sampling = 1%:number_of_subtrials_per_sampling
        best_csrn = train_csrn(csrn_training, number_of_training_samples, number_of_recurrent_units);
        
        mlp_training_indices = randperm(number_of_grid_locations, number_of_training_samples);
        mlp_validation_indices = setdiff(1:number_of_grid_locations, mlp_training_indices);
        mlp_validation_indices = mlp_validation_indices(randperm(3));
        mlp_testing_indices = setdiff(1:number_of_grid_locations, [mlp_training_indices, mlp_validation_indices]);
        
        mlp_training_vec = reshape(mlp_all(mlp_training_indices),[],1); %#ok<PFBNS>
        mlp_training_min = min(mlp_training_vec);
        mlp_training_max = max(mlp_training_vec);
            
        if mlp_training_min ~= mlp_training_max
            mlp_training_targets = (mlp_all(mlp_training_indices) - mlp_training_min) / (mlp_training_max - mlp_training_min);
            mlp_validation_targets = (mlp_all(mlp_validation_indices) - mlp_training_min) / (mlp_training_max - mlp_training_min);
            mlp_testing_targets = (mlp_all(mlp_testing_indices) - mlp_training_min) / (mlp_training_max - mlp_training_min);
        else
            mlp_training_targets = mlp_all(mlp_training_indices) / mlp_training_max;
            mlp_validation_targets = mlp_all(mlp_validation_indices) / mlp_training_max;
            mlp_testing_targets = mlp_all(mlp_testing_indices) / mlp_training_max;
        end
        
        best_mlp = train_mlp(...
            mlp_training_indices,mlp_training_targets, ...
            mlp_validation_indices,mlp_validation_targets);
        
        %testing
        csrn_testing_mask = zeros(grid_size);
        for mask_index = mlp_training_indices
            csrn_testing_mask(mask_index) = 1;
        end
        csrn_testing_input = csrn_testing.*csrn_testing_mask;
        
        [~, csrn_testing_output] = ...
            best_csrn.run_grid( csrn_testing_input, csrn_testing_mask);
        
        original_csrn_testing_output = csrn_testing_output * (csrn_training_max - csrn_training_min) + csrn_training_min;
        original_csrn_testing_input = csrn_testing * (csrn_training_max - csrn_training_min) + csrn_training_min;
        
%         csrn_absolute_error{number_of_training_samples, subtrial_per_sampling} = ...
%             mean(abs(original_csrn_testing_input(mlp_testing_indices)-original_csrn_testing_output(mlp_testing_indices)));
%         csrn_relative_error{number_of_training_samples, subtrial_per_sampling} = ...
%             mean(abs(original_csrn_testing_input(mlp_testing_indices)-original_csrn_testing_output(mlp_testing_indices)))/...
%             mean(abs(original_csrn_testing_input(mlp_testing_indices)));%conservative
%         
%         [mlp_testing_xs, mlp_testing_ys] = ind2sub([5,5],mlp_testing_indices);
%         mlp_testing_xs = mlp_testing_xs/5;
%         mlp_testing_ys = mlp_testing_ys/5;
%         
%         number_of_mlp_testing_indices = length(mlp_testing_xs);
%         mlp_absolute_error{number_of_training_samples, subtrial_per_sampling} = 0;
%         mlp_relative_error{number_of_training_samples, subtrial_per_sampling} = 0;%conservative
%         for mlp_input_index = 1:number_of_mlp_testing_indices
%             [~, mlp_testing_output] = ...
%             best_mlp.run_point( mlp_testing_xs(mlp_input_index), mlp_testing_ys(mlp_input_index));
%         
%             if mlp_training_min ~= mlp_training_max
%                 original_mlp_testing_targets = mlp_testing_targets * (mlp_training_max - mlp_training_min) + mlp_training_min;
%                 original_mlp_testing_output = mlp_testing_output * (mlp_training_max - mlp_training_min) + mlp_training_min;
%             else
%                 original_mlp_testing_targets = mlp_testing_targets * mlp_training_max;
%                 original_mlp_testing_output = mlp_testing_output * mlp_training_max;
%             end
%         
%             mlp_absolute_error{number_of_training_samples, subtrial_per_sampling} = ...
%                 mlp_absolute_error{number_of_training_samples, subtrial_per_sampling} + ...
%                 abs(original_mlp_testing_targets(mlp_input_index)-original_mlp_testing_output)/number_of_mlp_testing_indices;
%             mlp_relative_error{number_of_training_samples, subtrial_per_sampling} = ...
%                 mlp_relative_error{number_of_training_samples, subtrial_per_sampling} + ...
%                 abs(original_mlp_testing_targets(mlp_input_index)-original_mlp_testing_output)/number_of_mlp_testing_indices/...
%                 mean(abs(original_mlp_testing_targets));%conservative
%         end
       
    end
    save(['sampling_',num2str(number_of_training_samples),'.mat']);
end