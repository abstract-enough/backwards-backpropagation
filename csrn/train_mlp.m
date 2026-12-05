function best_mlp = train_mlp( ...
    training_indices, training_targets, ...
    validation_indices, validation_targets)

[training_xs, training_ys] = ind2sub([5,5],training_indices);
training_xs = training_xs/5;
training_ys = training_ys/5;

[validation_xs, validation_ys] = ind2sub([5,5],validation_indices);
validation_xs = validation_xs/5;
validation_ys = validation_ys/5;

mlp_object = mlp();

smallest_error = inf;

batch_size = length(training_indices);

epoch = 1;
while epoch < 500
    
    jacobian = zeros(numel(mlp_object.input_to_hidden_weights)+numel(mlp_object.hidden_to_output_weights), batch_size);
    
    for input_index = 1:batch_size
        
        [mlp_object, ~, jacobian_vector] = ...
            mlp_object.run_point( training_xs(input_index), training_ys(input_index), training_targets(input_index));
        
        jacobian(:,input_index) = jacobian_vector;
        
    end
    
    for weight_update_index = 1:batch_size
        
        weight_update_1 = reshape(jacobian(1:numel(mlp_object.input_to_hidden_weights),weight_update_index),size(mlp_object.input_to_hidden_weights));
        weight_update_2 = reshape(jacobian(numel(mlp_object.input_to_hidden_weights)+1:end,weight_update_index),size(mlp_object.hidden_to_output_weights));
        
        mlp_object.input_to_hidden_weights = ...
            mlp_object.input_to_hidden_weights -...
            0.01*weight_update_1;
        
        mlp_object.hidden_to_output_weights = ...
            mlp_object.hidden_to_output_weights -...
            0.001*weight_update_2;
        
    end
    
    error = 0;
    for input_index = 1:length(training_indices)
        
        [~, training_output] = ...
            mlp_object.run_point(training_xs(input_index), training_ys(input_index));
        
        error = error + abs(training_targets(input_index)-training_output);
        
    end
    for input_index = 1:length(validation_indices)
        
        [~, validation_output] = ...
            mlp_object.run_point(validation_xs(input_index), validation_ys(input_index));
        
        error = error + abs(validation_targets(input_index)-validation_output);
        
    end
    
    if error < smallest_error*.9
        best_mlp = mlp_object;
        smallest_error = error;
    end
    
    epoch = epoch + 1;
end



