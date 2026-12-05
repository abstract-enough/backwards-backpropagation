function best_csrn = train_csrn( training_grids, samples_per_grid, number_of_recurrent_units )

smallest_training_error = inf;

csrn_object = csrn( number_of_recurrent_units );
best_csrn = csrn_object;

grid_size = [size(training_grids,1),size(training_grids,2)];
batch_size = size(training_grids,3);
number_of_grid_locations = prod(grid_size);
number_of_jacobian_vectors = batch_size*number_of_grid_locations;

epoch = 1;
while epoch<=500
    
    jacobian = zeros(numel(csrn_object.shared_weight_matrix), number_of_jacobian_vectors);
    
    training_error = 0;
    for batch_index = 1:batch_size
        
        training_target = training_grids(:,:,batch_index);
        
        training_mask_indices = randperm(25,samples_per_grid);
        training_mask = zeros(grid_size);
        for mask_index = training_mask_indices
            training_mask(mask_index) = 1;
        end
        
        training_input = training_grids(:,:,batch_index).*training_mask;

        [csrn_object, training_output, jacobian_vectors] = ...
            csrn_object.run_grid( training_input, training_mask, training_target); 
        
        jacobian(:,(batch_index-1)*number_of_grid_locations+(1:number_of_grid_locations)) = jacobian_vectors;
        
        training_error = training_error + ...
            mean( abs(training_target(:)-training_output(:)) )...
            / mean(training_target(:)) / batch_size;
        
    end
    
    for weight_update_index = 1:number_of_jacobian_vectors
        
        weight_update = reshape(jacobian(:,weight_update_index),size(csrn_object.shared_weight_matrix));
        
        csrn_object.shared_weight_matrix = ...
            csrn_object.shared_weight_matrix -...
            0.001*weight_update; 
    end
    
    
    if training_error < smallest_training_error*.9%keep earlier errors conservativelys
        best_csrn = csrn_object;
        smallest_training_error = training_error;
    end
    
    epoch = epoch + 1;
end